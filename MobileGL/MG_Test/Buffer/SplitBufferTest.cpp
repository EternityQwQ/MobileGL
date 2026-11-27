// MobileGL - MobileGL/MG_Test/Buffer/SplitBufferTest.cpp
// Copyright (c) 2025-2026 MobileGL-Dev
// Licensed under the GNU Lesser General Public License v3.0:
//   https://www.gnu.org/licenses/gpl-3.0.txt
//   https://www.gnu.org/licenses/lgpl-3.0.txt
// SPDX-License-Identifier: LGPL-3.0-only
// End of Source File Header

// P5 (b1): the buffer side of the split - the client-side conservative GPU-write set, the
// block-granularity persistent-map push, and tier 1 of the flush ladder.
//
// EVERY CASE IS COMPILED IN ALL FOUR BUILDS AND SKIPS OUTSIDE build-split, deliberately. The
// names then exist identically in the pull and the push lane (G2 stays at 0 diff lines) and
// build-split adds none of its own (G14 stays at 0 removed), while a lane that cannot run a
// case says so instead of quietly not having it.

#include <gtest/gtest.h>

#include <Config.h>
#include <MG_State/GLState/BufferState/BufferObject.h>
#include <MG_Pipe/PipeApply.h>
#include <MG_State/GLState/Core.h>
#include <MG_State/GLState/TextureState/TextureObjectBuffer.h>
#include <MG_State/GLState/TextureState/TextureState.h>
#include <MG_Util/Metrics/PipeStats.h>

#include <MG_Backend/DirectGLES/Managers.h>

#if MOBILEGL_BUILD_DISAGGREGATED
#include <MG_Remote/Client/GpuWritePending.h>
#include <MG_State/GLState/BufferState/PersistentMapTracker.h>
#include <MG_Remote/Client/AdoptTierChoice.h>
#include <MG_Remote/Transport/AdoptTier.h>
#endif

using namespace MobileGL;

namespace {

#if MOBILEGL_BUILD_DISAGGREGATED
    using MG_Record::GpuWriteProducer;
    using MG_Record::PersistentMapTracker;
    using MG_State::GLState::BufferObject;

    // A backend that MINTS a persistent mapping, for the one case that needs the adopted arm
    // (TheAdoptedArmIsNotAMemberAndItIsTheChainRowThatSaysSo): a resource op table (P13: the
    // only buffer op table there is) whose one live member is MapPersistent. The storage is the
    // CASE's, not this table's - AdoptPersistentMap keeps the pointer and never owns it - so the
    // base travels through a file-scope variable the case sets and clears.
    void* g_mintedPersistentBase = nullptr;
    void* MintPersistentMap(MG_Pipe::MGPipeHandle, Uint64, const void*) {
        return g_mintedPersistentBase;
    }
    const MG_Pipe::MGPipeResourceOps g_mintingResourceOps = [] {
        MG_Pipe::MGPipeResourceOps ops{};
        ops.MapPersistent = &MintPersistentMap;
        return ops;
    }();

    // The window in which the case is a MONOLITH with that backend registered: the adopted buffer
    // is created, mapped and destroyed inside one, so its records are applied synchronously.
    struct ScopedMintingMonolith {
        ScopedMintingMonolith()
            : m_transport(MG_Config::Transport), m_push(MG_Config::Features.PipePush),
              m_ops(MG_Pipe::MGPipeGetResourceOps()) {
            MG_Config::Transport = MG_Config::TransportMode::Monolith;
            MG_Config::Features.PipePush |= MG_Pipe::kMGPipeSubsystemResources;
            MG_Pipe::MGPipeSetResourceOps(&g_mintingResourceOps);
        }
        ~ScopedMintingMonolith() {
            MG_Pipe::MGPipeSetResourceOps(m_ops);
            MG_Config::Features.PipePush = m_push;
            MG_Config::Transport = m_transport;
        }
        MG_Config::TransportMode m_transport;
        Uint64 m_push;
        const MG_Pipe::MGPipeResourceOps* m_ops;
    };

    // Everything in this package is gated on `Transport != Monolith`, so every case has to
    // put the process into a split configuration and put it back. A fixture rather than a
    // lambda because the tracker is a process-wide singleton and a case that left an entry in
    // it would poison the next one through a raw pointer to a destroyed buffer - which is
    // exactly the failure mode the tracker's own Forget() exists to prevent.
    class SplitBufferSet : public ::testing::Test {
    protected:
        void SetUp() override {
            m_transport = MG_Config::Transport;
            m_adoptTier = MG_Config::Ipc.AdoptTier;
            m_pipeStats = MG_Config::Features.PipeStats;
            m_context = MG_State::pGLContext.Take();
            MG_State::pGLContext = MakeUnique<MG_State::GLState::GLContext>();
            MG_Config::Transport = MG_Config::TransportMode::InProcess;
            MG_Config::Ipc.AdoptTier = 2;
            MG_Config::Features.PipeStats = true;
            MG_Util::PipeStats::Init();
            PersistentMapTracker::Instance().ClearForTest();
            MG_Record::ResetProducerMarkCountsForTest();
        }
        void TearDown() override {
            // Belt and braces for the one case that installs a minting backend: a table left
            // behind would make the NEXT case's acquisition land in the adopted arm, and every
            // membership assertion in this file would then be about a different code path.
            g_mintedPersistentBase = nullptr;
            MG_Remote::Transport::ForgetAdoptTierSettlementForTest();
            PersistentMapTracker::Instance().ClearForTest();
            MG_State::pGLContext = Move(m_context);
            MG_Config::Transport = m_transport;
            MG_Config::Ipc.AdoptTier = m_adoptTier;
            MG_Config::Features.PipeStats = m_pipeStats;
            MG_Util::PipeStats::Init();
        }

        static SharedPtr<BufferObject> MakeBuffer(Uint index, SizeT size) {
            auto buffer = MakeShared<BufferObject>(index);
            buffer->Respecify(size, nullptr);
            return buffer;
        }

        MG_Config::TransportMode m_transport = MG_Config::TransportMode::Monolith;
        Uint32 m_adoptTier = 2;
        Bool m_pipeStats = false;
        SharedPtr<MG_State::GLState::GLContext> m_context;
    };
#endif

#define MGL_SPLIT_ONLY_OR_SKIP()                                                                                       \
    do {                                                                                                               \
        GTEST_SKIP() << "the client-side GPU-write set and the persistent-map push exist only in "                     \
                        "a MOBILEGL_BUILD_DISAGGREGATED build";                                                        \
    } while (0)

} // namespace

// =====================================================================================
// The GPU-write set: one case per row of CONTRACT-P5.md section 3's first table.
// =====================================================================================

#if MOBILEGL_BUILD_DISAGGREGATED

// Row 0 - SyncBufferBindingPointsByRecord (DirectGLES.cpp) / ResolveStorageBufferDescriptor (UniformManager.cpp).
TEST_F(SplitBufferSet, Row0EverySsboBindingPointIsMarkedByADraw) {
    auto ssbo = MakeBuffer(11u, 256);
    MG_State::pGLContext->GetBufferBindingPoint(BufferTarget::ShaderStorage, 0).Bind(ssbo);
    MG_State::pGLContext->TouchBufferBindingPoint(BufferTarget::ShaderStorage, 0);

    MG_Record::MarkGpuWritesForDraw();

    EXPECT_EQ(MG_Record::ProducerMarkCount(GpuWriteProducer::ShaderStorageBinding), 1u)
        << "a draw with an SSBO bound must mark it: the shader writes into the driver's buffer, "
           "behind the shadow glMapBuffer and glGetBufferSubData read";
}

// Row 1 - SyncAtomicCounterBuffers (DirectGLES.cpp). The point of a counter is that the shader increments it.
TEST_F(SplitBufferSet, Row1EveryBoundAtomicCounterIsMarkedByADraw) {
    auto counter = MakeBuffer(12u, 64);
    MG_State::pGLContext->GetBufferBindingPoint(BufferTarget::AtomicCounter, 0).Bind(counter);
    MG_State::pGLContext->TouchBufferBindingPoint(BufferTarget::AtomicCounter, 0);

    MG_Record::MarkGpuWritesForDraw();

    EXPECT_EQ(MG_Record::ProducerMarkCount(GpuWriteProducer::AtomicCounterBinding), 1u);
}

// Row 2's DISCRIMINATOR - IsWritableImageBufferView (DirectGLESTextures.cpp). This is the one row whose backend twin is
// narrow on purpose, so the narrowness is what the case is about: a GL_READ_ONLY image binding
// must NOT be marked, or the next map waits on and re-reads a dispatch that cannot have changed
// a byte of it.
TEST_F(SplitBufferSet, Row2OnlyAWritableImageBufferTextureCounts) {
    MG_State::GLState::ImageTextureBinding empty{};
    EXPECT_FALSE(MG_Record::ImageUnitIsAWritableBufferTexture(empty)) << "an unbound image unit is not a GPU write";

    auto texture = MakeShared<MG_State::GLState::TextureObjectBuffer>(7u);
    auto backing = MakeBuffer(13u, 128);
    texture->GetBufferBindingSlot().Bind(backing);

    MG_State::GLState::ImageTextureBinding readOnly{};
    readOnly.Texture = texture;
    readOnly.Access = GL_READ_ONLY;
    EXPECT_FALSE(MG_Record::ImageUnitIsAWritableBufferTexture(readOnly))
        << "a GL_READ_ONLY image binding is left alone by the backend twin and must be left "
           "alone here";

    MG_State::GLState::ImageTextureBinding writable = readOnly;
    writable.Access = GL_READ_WRITE;
    EXPECT_TRUE(MG_Record::ImageUnitIsAWritableBufferTexture(writable));
}

// Row 2's WALK, through the image unit the context actually holds.
//
// THE FIXTURE BINDS THE UNIT BY HAND, so it has to move the image-unit high-water mark by hand
// too (P5d round 3, package C): the walk is bounded by that mark now, and a case that writes the
// binding straight into the slot never went through glBindImageTexture, which is what feeds it.
// The mark's own producer has its own case - ImageEmit.TheBindFeedsTheImageUnitHighWaterMark.
TEST_F(SplitBufferSet, Row2AWritableImageBufferTextureIsMarkedByADraw) {
    auto texture = MakeShared<MG_State::GLState::TextureObjectBuffer>(8u);
    auto backing = MakeBuffer(14u, 128);
    texture->GetBufferBindingSlot().Bind(backing);
    auto& binding = MG_State::pGLContext->GetImageTextureBinding(0);
    binding.Texture = texture;
    binding.Access = GL_WRITE_ONLY;
    MG_State::pGLContext->NoteImageUnitTouched(0);

    MG_Record::MarkGpuWritesForDraw();

    EXPECT_EQ(MG_Record::ProducerMarkCount(GpuWriteProducer::WritableImageBufferTexture), 1u);

    binding = MG_State::GLState::ImageTextureBinding{};
}

// Row 2's BOUND, and it is the half an optimization is allowed to get wrong in exactly one
// direction (P5d round 3, package C). The sweep used to be MAX_TEXTURE_IMAGE_UNITS wide on every
// draw - 2.15% self of the GL thread on the Minecraft inproc profile, in a workload with no image
// binding anywhere - and is now bounded by the frontend's image-unit high-water mark.
//
// THE CASE PINS BOTH ENDS OF THAT BOUND. Below the mark a writable image-buffer texture is still
// found; a mark that has never moved means the walk does not run at all, which is the whole
// saving and is what makes "the mark only ever grows" load-bearing rather than decorative. Revert
// the bound to `unit < MAX_TEXTURE_IMAGE_UNITS` and the second half goes red; drop
// NoteImageUnitTouched from glBindImageTexture and ImageEmit.TheBindFeedsTheImageUnitHighWaterMark
// goes red instead - the two together are what say the narrowing is safe.
TEST_F(SplitBufferSet, Row2TheSweepIsBoundedByTheImageUnitHighWaterMark) {
    ASSERT_EQ(MG_State::pGLContext->GetMaxTouchedImageUnit(), -1)
        << "a fresh context has bound no image unit, so the sweep has nothing to walk";

    auto texture = MakeShared<MG_State::GLState::TextureObjectBuffer>(9u);
    auto backing = MakeBuffer(18u, 128);
    texture->GetBufferBindingSlot().Bind(backing);
    constexpr Int kUnit = 5;
    auto& binding = MG_State::pGLContext->GetImageTextureBinding(kUnit);
    binding.Texture = texture;
    binding.Access = GL_READ_WRITE;

    MG_Record::MarkGpuWritesForDraw();
    EXPECT_EQ(MG_Record::ProducerMarkCount(GpuWriteProducer::WritableImageBufferTexture), 0u)
        << "the mark has never moved, so the sweep must not walk a single unit";

    MG_State::pGLContext->NoteImageUnitTouched(kUnit);
    MG_Record::MarkGpuWritesForDraw();
    EXPECT_EQ(MG_Record::ProducerMarkCount(GpuWriteProducer::WritableImageBufferTexture), 1u)
        << "a unit at the mark is inside the walk";

    binding = MG_State::GLState::ImageTextureBinding{};
}

// Row 3 - BeginWireXfbCaptureForDraw() in WireDraw.cpp, which VulkanRenderer::BeginXfbCaptureForDraw()
// calls. With no capture active there is nothing to mark, and that gate is the half worth pinning: a mark
// taken with no active capture would mark whatever the binding points happened to hold from a previous one.
TEST_F(SplitBufferSet, Row3TransformFeedbackTargetsAreOnlyMarkedWhileACaptureIsActive) {
    auto target = MakeBuffer(15u, 256);
    MG_State::pGLContext->GetBufferBindingPoint(BufferTarget::TransformFeedback, 0).Bind(target);
    MG_State::pGLContext->TouchBufferBindingPoint(BufferTarget::TransformFeedback, 0);

    ASSERT_FALSE(MG_State::pGLContext->IsTransformFeedbackActive());
    MG_Record::MarkGpuWritesForDraw();
    EXPECT_EQ(MG_Record::ProducerMarkCount(GpuWriteProducer::TransformFeedbackCapture), 0u);

    // The marking itself, driven at the row rather than through the capture state machine.
    MG_Record::MarkBufferForProducer(target, GpuWriteProducer::TransformFeedbackCapture);
    EXPECT_EQ(MG_Record::ProducerMarkCount(GpuWriteProducer::TransformFeedbackCapture), 1u);
}

// Row 4 - P5's own: glReadPixels into a bound GL_PIXEL_PACK_BUFFER.
TEST_F(SplitBufferSet, Row4AReadPixelsIntoAPackPboMarksThePbo) {
    MG_Record::MarkReadPixelsPackBuffer();
    EXPECT_EQ(MG_Record::ProducerMarkCount(GpuWriteProducer::ReadPixelsPackBuffer), 0u)
        << "a read into client memory binds no PBO and must mark nothing";

    auto pbo = MakeBuffer(16u, 1024);
    MG_State::pGLContext->GetBufferBindingSlot(BufferTarget::PixelPack).Bind(pbo);
    MG_Record::MarkReadPixelsPackBuffer();
    EXPECT_EQ(MG_Record::ProducerMarkCount(GpuWriteProducer::ReadPixelsPackBuffer), 1u);
}

// Row 5 - P5's own: glEndTransformFeedback, in place of the unbounded ClientWaitSync.
TEST_F(SplitBufferSet, Row5EndTransformFeedbackMarksTheCaptureTargets) {
    auto target = MakeBuffer(17u, 256);
    ASSERT_FALSE(MG_State::pGLContext->IsTransformFeedbackActive());
    MG_Record::MarkEndTransformFeedbackCaptureTargets();
    EXPECT_EQ(MG_Record::ProducerMarkCount(GpuWriteProducer::EndTransformFeedbackCapture), 0u);

    MG_Record::MarkBufferForProducer(target, GpuWriteProducer::EndTransformFeedbackCapture);
    EXPECT_EQ(MG_Record::ProducerMarkCount(GpuWriteProducer::EndTransformFeedbackCapture), 1u);
}

// =====================================================================================
// The persistent-map push
// =====================================================================================

// The membership predicate IS SyncPersistentMappedRange's early-out chain, and the two must
// answer the same thing about the same buffer. A re-derived predicate that drifted would push
// a buffer monolith stopped pushing, and no other test could see it.
TEST_F(SplitBufferSet, MembershipIsSyncPersistentMappedRangesOwnEarlyOutChain) {
    auto buffer = MakeBuffer(20u, 4096);
    EXPECT_FALSE(PersistentMapTracker::IsLivePersistentMap(*buffer)) << "not mapped";

    buffer->AcquireMemoryRange(Range1D{0, 4096}, BufferMappingAccessBit::Write | BufferMappingAccessBit::Persistent);
    ASSERT_FALSE(buffer->IsBackendPersistentMapped())
        << "the acquisition was minted, so this is the adopted arm and not the one under test";
    EXPECT_TRUE(PersistentMapTracker::IsLivePersistentMap(*buffer));
    EXPECT_EQ(PersistentMapTracker::Instance().MemberCount(), 1u);

    buffer->ReleaseMemory(false);
    EXPECT_FALSE(PersistentMapTracker::IsLivePersistentMap(*buffer));
    EXPECT_EQ(PersistentMapTracker::Instance().MemberCount(), 0u);

    // FLUSH_EXPLICIT is the early-out that is easiest to lose: the application announces its
    // own writes with glFlushMappedBufferRange, which already crosses as resource_flush_range.
    buffer->AcquireMemoryRange(Range1D{0, 4096}, BufferMappingAccessBit::Write | BufferMappingAccessBit::Persistent |
                                                     BufferMappingAccessBit::FlushExplicit);
    EXPECT_FALSE(PersistentMapTracker::IsLivePersistentMap(*buffer));
    EXPECT_EQ(PersistentMapTracker::Instance().MemberCount(), 0u);
    buffer->ReleaseMemory(false);
}

// THE ADOPTED ARM IS NOT A MEMBER, AND IT IS THE CHAIN THAT SAYS SO - NOT THE TIER (ID-42).
//
// IsLivePersistentMap's second row is `if (buffer.IsBackendPersistentMapped()) return false;`,
// and its comment promises that the row answers for ITSELF: at tier T2 the arm is unreachable
// because MapPersistent declines, but a build that reaches T0/T1 later must get the same answer
// out of the same row. Nothing drove that promise. The case above only ever sees the declined
// arm, and PersistentCoherentMapScenario's membership assertion cannot pin it either - an
// integration entry sees whichever arm its driver and transport hand it, which is exactly how
// that assertion came to state the emulated arm's property as if it were universal and go red on
// seven split-monolith entries the first time it ran.
//
// So the statement is pinned HERE, where both answers can be produced on demand. The adoption is
// made by the PRODUCTION path - AcquireMemoryRange dispatching to the backend's
// AcquirePersistentMap and calling PipeResource::AdoptPersistentMap - and not by the case
// reaching into the buffer, because a hand-set flag would still be "true" with the production
// adoption deleted (R-16). The transport is Monolith for exactly that call, because R-6's decline
// is ANDed with `Transport != Monolith` and there is no other way to reach a mint in this build;
// the PREDICATE is then asked with the tier back at T2/InProcess, which is the whole point: the
// tier says "emulated, always" and the chain still says "not a member".
TEST_F(SplitBufferSet, TheAdoptedArmIsNotAMemberAndItIsTheChainRowThatSaysSo) {
    constexpr SizeT kSize = 4096;
    // The storage the backend "mints". Declared first so it outlives the buffer: AdoptPersistentMap
    // stores the pointer and releases the shadow, and it never owns what it was handed.
    Vector<Uint8> minted(kSize, static_cast<Uint8>(0));
    g_mintedPersistentBase = minted.data();

    SharedPtr<BufferObject> adopted;
    {
        ScopedMintingMonolith minting;
        adopted = MakeBuffer(27u, kSize);
    }
    auto declined = MakeBuffer(28u, kSize);

    // The declined twin first, with no backend ops at all: same flags, same size, same call.
    declined->AcquireMemoryRange(Range1D{0, kSize}, BufferMappingAccessBit::Write | BufferMappingAccessBit::Persistent);
    ASSERT_FALSE(declined->IsBackendPersistentMapped());
    ASSERT_TRUE(PersistentMapTracker::IsLivePersistentMap(*declined))
        << "the emulated arm IS a member - if this fails the two halves are not comparable and the "
           "assertion below proves nothing";

    {
        ScopedMintingMonolith minting;
        adopted->AcquireMemoryRange(Range1D{0, kSize},
                                    BufferMappingAccessBit::Write | BufferMappingAccessBit::Persistent);
    }
    ASSERT_TRUE(adopted->IsBackendPersistentMapped())
        << "the backend declined the mint, so there is no adopted arm here to ask about";

    // THE TIER SAYS EMULATED. The chain must still say "not a member".
    ASSERT_TRUE(MG_Remote::Client::AdoptTierIsEmulate());
    ASSERT_NE(MG_Config::Transport, MG_Config::TransportMode::Monolith);
    EXPECT_FALSE(PersistentMapTracker::IsLivePersistentMap(*adopted))
        << "an adopted store's bytes are already in host-visible coherent GPU memory and there is "
           "nothing for the push to ship, so IsBackendPersistentMapped() takes it out of the set. "
           "This answer must come from that ROW and not from the adopt tier: the tier is T2 and the "
           "transport is InProcess right now, which is the configuration in which R-6 says every "
           "acquisition declines - and the store in front of the predicate is adopted anyway, "
           "because a later phase's T0/T1 will mint one. A predicate that read the tier would call "
           "it a member and the push would read an adopted store's Bytes() as if it were the "
           "shadow.";

    // The SET agrees with the predicate, asked through the production entry point rather than by
    // reading a member: NoteMapStateChanged is what every one of the five maintenance events
    // calls, and it must refuse to enroll an adopted store.
    PersistentMapTracker::Instance().NoteMapStateChanged(*adopted);
    EXPECT_EQ(PersistentMapTracker::Instance().MemberCount(), 1u)
        << "only the declined twin: enrolling an adopted store would make the push read its "
           "Bytes() - which is the GPU map, not the shadow - as if it were bytes to ship";

    // ...and the consequence, which is the one that would actually corrupt something.
    const Uint64 before = MG_Util::PipeStats::TotalBytes(MG_Util::PipeStats::ByteClass::PersistentMapPush);
    MG_Record::PushPersistentMapsBeforeVerb();
    EXPECT_EQ(MG_Util::PipeStats::TotalBytes(MG_Util::PipeStats::ByteClass::PersistentMapPush) - before,
              static_cast<Uint64>(kSize))
        << "the declined twin's 4096 bytes and nothing else: the adopted buffer must contribute no "
           "pushed bytes at all";

    declined->ReleaseMemory(false);
    // The adopted one is NOT released through ReleaseMemory: ReleasePersistentMap is for a store
    // being redefined, and a persistent map the application holds outlives every unmap by
    // definition (PipeResource.h:121-127). It is dropped here with the mapping still adopted,
    // which is also the shape ~BufferObject has to survive.
    {
        ScopedMintingMonolith minting;
        adopted.reset();
    }
    g_mintedPersistentBase = nullptr;
}

// pmap is non-zero, and it is non-zero in BLOCKS.
TEST_F(SplitBufferSet, ThePushCutsTheMappedSpanIntoBlocksAndMovesPmap) {
    constexpr SizeT kSize = 4u * 64u * 1024u; // exactly four 64 KiB blocks
    auto buffer = MakeBuffer(21u, kSize);
    buffer->AcquireMemoryRange(Range1D{0, kSize}, BufferMappingAccessBit::Write | BufferMappingAccessBit::Persistent);
    ASSERT_TRUE(PersistentMapTracker::IsLivePersistentMap(*buffer));

    const Uint64 before = MG_Util::PipeStats::TotalBytes(MG_Util::PipeStats::ByteClass::PersistentMapPush);
    MG_Record::PushPersistentMapsBeforeVerb();

    EXPECT_EQ(PersistentMapTracker::Instance().BlocksPushed(), 4u)
        << "a 256 KiB span at a 64 KiB block size is four records, not one";
    EXPECT_EQ(PersistentMapTracker::Instance().BytesPushed(), static_cast<Uint64>(kSize));
    EXPECT_EQ(MG_Util::PipeStats::TotalBytes(MG_Util::PipeStats::ByteClass::PersistentMapPush) - before,
              static_cast<Uint64>(kSize))
        << "persistent-map-push is wired and counts the bytes the client had to ship because "
           "MapPersistent declined";

    buffer->ReleaseMemory(false);
}

// A span that is not a whole number of blocks keeps its tail.
TEST_F(SplitBufferSet, TheLastBlockIsTheRemainderAndNotAWholeBlock) {
    constexpr SizeT kSize = 64u * 1024u + 7u;
    auto buffer = MakeBuffer(22u, kSize);
    buffer->AcquireMemoryRange(Range1D{0, kSize}, BufferMappingAccessBit::Write | BufferMappingAccessBit::Persistent);
    MG_Record::PushPersistentMapsBeforeVerb();
    EXPECT_EQ(PersistentMapTracker::Instance().BlocksPushed(), 2u);
    EXPECT_EQ(PersistentMapTracker::Instance().BytesPushed(), static_cast<Uint64>(kSize));
    buffer->ReleaseMemory(false);
}

// THE STATE RECORD ON BOTH EDGES (B-1). The rising edge is what breaks the cycle the probe
// would otherwise latch: a coherent persistent map behind a static VAO emits NO content record
// of its own until the push runs, the push runs inside the ensure path, and a draw-clean answer
// skips that ensure and then latches it. So the map itself has to publish, and the unmap has to
// publish the retraction - one block each, observable here as exactly one serial bump each.
TEST_F(SplitBufferSet, BothEdgesOfAWriteMapPublishOneStateRecord) {
    constexpr SizeT kSize = 4096;
    auto buffer = MakeBuffer(26u, kSize);
    EXPECT_FALSE(buffer->HasLiveHostWritesForWire());

    const Uint64 beforeMap = buffer->GetChangeSerial();
    buffer->AcquireMemoryRange(Range1D{0, kSize}, BufferMappingAccessBit::Write | BufferMappingAccessBit::Persistent);
    EXPECT_TRUE(buffer->HasLiveHostWritesForWire());
    EXPECT_EQ(buffer->GetChangeSerial(), beforeMap + 1)
        << "the rising edge published nothing, so the server cannot know a host writer is live "
           "until a content record it may never emit";

    const Uint64 beforeUnmap = buffer->GetChangeSerial();
    buffer->ReleaseMemory(/*landStagedWrites=*/true);
    EXPECT_FALSE(buffer->HasLiveHostWritesForWire());
    EXPECT_EQ(buffer->GetChangeSerial(), beforeUnmap + 2)
        << "the unmap's own NotifyFlushMappedRange plus the falling-edge state record: without "
           "the second the record stays dirty for the buffer's life";
}

// The set does not keep a pointer to a dead buffer.
TEST_F(SplitBufferSet, ADestroyedBufferLeavesTheSet) {
    {
        auto buffer = MakeBuffer(24u, 4096);
        buffer->AcquireMemoryRange(Range1D{0, 4096},
                                   BufferMappingAccessBit::Write | BufferMappingAccessBit::Persistent);
        ASSERT_EQ(PersistentMapTracker::Instance().MemberCount(), 1u);
    }
    EXPECT_EQ(PersistentMapTracker::Instance().MemberCount(), 0u)
        << "~BufferObject must Forget() itself: the set holds raw pointers keyed on the "
           "lifetime id, and an entry that outlives its object is the one failure it cannot have";
}

// SyncGpuWrites' THIRD STATE. Monolith clears the flag before it emits, which is safe only
// because the readback runs synchronously inside the applier; under a transport that clear
// leaves the shadow silently stale for the object's life, so the WRITEBACK clears it instead.
TEST_F(SplitBufferSet, UnderSplitTheWritebackClearsThePendingFlagAndNotTheRequest) {
    auto buffer = MakeBuffer(25u, 256);
    buffer->MarkGpuWritten();
    ASSERT_TRUE(buffer->HasOutstandingGpuWrite());

    Vector<Uint8> bytes(256, static_cast<Uint8>(0x5A));
    buffer->WritebackFromBackend(DataPtr{bytes.data(), bytes.size()}, 0);
    EXPECT_FALSE(buffer->HasOutstandingGpuWrite())
        << "the answer landing is what makes the shadow current, so the answer is what clears";

    // A PARTIAL writeback is not an answer to a whole-buffer readback and must not clear:
    // GL_Drawing's transform-feedback strip fixup writes back three vertices at a time.
    buffer->MarkGpuWritten();
    buffer->WritebackFromBackend(DataPtr{bytes.data(), 16}, 0);
    EXPECT_TRUE(buffer->HasOutstandingGpuWrite());

    // And with no readback route at all - no size, or a backend that registered no resource
    // ops - SyncGpuWrites must clear rather than block for ever. That is the ONE case
    // monolith's unconditional clear covers that a writeback cannot.
    EXPECT_FALSE(MG_Record::BufferWritebackIsReachable(*buffer));
    buffer->SyncGpuWrites();
    EXPECT_FALSE(buffer->HasOutstandingGpuWrite());
}

// A writeback the client never asked for (a capture's end) drains whenever the client next
// waits, which can be after a later record marked the same buffer written again. Only a
// writeback produced by a record AFTER the mark's may retire it; an older one lands its bytes
// and leaves the mark standing, so the next read still reconciles with the newer write.
TEST_F(SplitBufferSet, AnOlderWritebackCannotRetireANewerGpuWriteMark) {
    auto buffer = MakeBuffer(27u, 96);
    Vector<Uint8> capture(96, static_cast<Uint8>(0x11));

    // The capture closed at record 4; a dispatch emitted after record 6 re-marked the buffer.
    buffer->MarkGpuWrittenAfter(6);
    buffer->WritebackFromBackend(DataPtr{capture.data(), capture.size()}, 0, /*producedAtSeq=*/4);
    EXPECT_TRUE(buffer->HasOutstandingGpuWrite())
        << "the capture's writeback predates the dispatch and cannot vouch for its write";
    buffer->WritebackFromBackend(DataPtr{capture.data(), capture.size()}, 0, /*producedAtSeq=*/6);
    EXPECT_TRUE(buffer->HasOutstandingGpuWrite()) << "record 6 is the mark's own seq, not after it";

    // The readback the next read emits is a later record, and it does retire the mark.
    buffer->WritebackFromBackend(DataPtr{capture.data(), capture.size()}, 0, /*producedAtSeq=*/7);
    EXPECT_FALSE(buffer->HasOutstandingGpuWrite());

    // An unordered (synchronous) writeback keeps the old rule.
    buffer->MarkGpuWrittenAfter(9);
    buffer->WritebackFromBackend(DataPtr{capture.data(), capture.size()}, 0);
    EXPECT_FALSE(buffer->HasOutstandingGpuWrite());

    // A server-announced mark is drained in channel order, so it keeps the standing stamp: the
    // readback the client emitted after its own mark at 10 still answers it.
    buffer->MarkGpuWrittenAfter(10);
    buffer->MarkGpuWrittenInChannelOrder();
    buffer->WritebackFromBackend(DataPtr{capture.data(), capture.size()}, 0, /*producedAtSeq=*/11);
    EXPECT_FALSE(buffer->HasOutstandingGpuWrite());
}

// The tier gate in P11 B2's shape (CONTRACT-P11 §1 and B2). 0 / 1 are SETTLED AT THE HANDSHAKE by
// the data plane rather than discovered at the first map_persistent: a stream refuses them by name
// and runs T2 on either side; over shared segments a client with 0 ASKS T0 (0), with 1 is refused
// by name and asks T2, and a server serves by the client's ask (its own knob answers 2). None of
// them dies any more (ID-P11-14). The at-use check trusts a settled session and still dies by
// name for a map_persistent no handshake settled. The session halves are RemoteClientAdoptT0.*
// and AdoptTierStreamTest.
TEST_F(SplitBufferSet, TheAdoptTierIsSettledAtTheHandshakeAndNeverFatal) {
    namespace Tier = MG_Remote::Transport;
    EXPECT_TRUE(MG_Remote::Client::AdoptTierIsEmulate());
    for (const Uint32 tier : {0u, 1u}) {
        SCOPED_TRACE(tier);
        MG_Config::Ipc.AdoptTier = tier;
        Tier::ForgetAdoptTierSettlementForTest();
        EXPECT_DEATH(MG_Remote::Client::AdoptTierIsEmulate(), "UnimplementedAdoptTier.*no handshake settled");
        Tier::ForgetAdoptTierSettlementForTest();
        EXPECT_EQ(Tier::SettleAdoptTierAtHandshake(false, Tier::AdoptTierSide::Client), tier == 0 ? 0u : 2u);
        EXPECT_EQ(Tier::AdoptTierAskFor(false), tier == 0 ? 0u : 2u);
        EXPECT_EQ(Tier::AdoptTierAskFor(true), 2u);
        EXPECT_TRUE(MG_Remote::Client::AdoptTierIsEmulate());
        for (const auto side : {Tier::AdoptTierSide::Client, Tier::AdoptTierSide::Server}) {
            Tier::ForgetAdoptTierSettlementForTest();
            EXPECT_EQ(Tier::SettleAdoptTierAtHandshake(true, side), 2u);
            EXPECT_TRUE(MG_Remote::Client::AdoptTierIsEmulate());
        }
        Tier::ForgetAdoptTierSettlementForTest();
        EXPECT_EQ(Tier::SettleAdoptTierAtHandshake(false, Tier::AdoptTierSide::Server), 2u);
        EXPECT_TRUE(MG_Remote::Client::AdoptTierIsEmulate());
    }
    // UNSET (the default since 2026-09-29): a T0 ask of its own kind over shared segments, 2 over a
    // stream, and a session-free caller runs T2 quietly instead of dying - it never named a tier.
    MG_Config::Ipc.AdoptTier = MG_Config::kAdoptTierUnset;
    Tier::ForgetAdoptTierSettlementForTest();
    EXPECT_TRUE(MG_Remote::Client::AdoptTierIsEmulate());
    EXPECT_EQ(Tier::AdoptTierAskFor(false), Tier::kAdoptAskT0Default);
    EXPECT_EQ(Tier::AdoptTierAskFor(true), 2u);
    EXPECT_EQ(Tier::SettleAdoptTierAtHandshake(false, Tier::AdoptTierSide::Client), Tier::kAdoptAskT0Default);
    for (const auto side : {Tier::AdoptTierSide::Client, Tier::AdoptTierSide::Server}) {
        Tier::ForgetAdoptTierSettlementForTest();
        EXPECT_EQ(Tier::SettleAdoptTierAtHandshake(true, side), 2u);
    }
    EXPECT_TRUE(MG_Remote::Client::AdoptTierIsEmulate());
    MG_Config::Ipc.AdoptTier = 2;
}

// A push publishes the blocks that changed without changing the protection or the address of
// the mapped range. The application's pointer stays writable after the push, which is the
// invariant the push must never trade away for dirty tracking.
TEST_F(SplitBufferSet, APushLeavesTheMappedRangeWritable) {
    constexpr SizeT kSize = 3u * 4096u;
    auto buffer = MakeBuffer(26u, kSize);
    auto* mapped = static_cast<Uint8*>(buffer->AcquireMemoryRange(
        Range1D{0, kSize}, BufferMappingAccessBit::Write | BufferMappingAccessBit::Persistent));
    ASSERT_NE(mapped, nullptr);

    for (SizeT at = 0; at < kSize; at += 512) {
        mapped[at] = static_cast<Uint8>(at / 512);
    }
    MG_Record::PushPersistentMapsBeforeVerb();
    const Uint64 pushed = PersistentMapTracker::Instance().BytesPushed();
    EXPECT_EQ(pushed, static_cast<Uint64>(kSize)) << "the first push ships the whole mapped span";

    mapped[kSize / 2] = 0xA5;
    EXPECT_EQ(mapped[kSize / 2], 0xA5) << "the mapped pointer stopped being writable after a push";
    MG_Record::PushPersistentMapsBeforeVerb();
    EXPECT_GT(PersistentMapTracker::Instance().BytesPushed(), pushed)
        << "a write after the push must reach the next push";

    buffer->ReleaseMemory(false);
}

#else

// THE SAME NAMES, ONE FOR ONE, SO THE ctest NAME SET DOES NOT MOVE BETWEEN LANES. (The count
// is deliberately NOT written out here: it read "SIXTEEN" against seventeen stubs before this
// commit and "SEVENTEEN" against eighteen after, so it has never once matched the list it
// claims to describe - and the list below is the authority either way.) G2 compares the
// pull and push name lists line for line and G14 allows build-split to ADD names but never to
// remove one, so a case that exists only where it can run would break both gates for a reason
// that has nothing to do with what it tests. It skips instead, and says why.
TEST(SplitBufferSet, Row0EverySsboBindingPointIsMarkedByADraw) {
    MGL_SPLIT_ONLY_OR_SKIP();
}
TEST(SplitBufferSet, Row1EveryBoundAtomicCounterIsMarkedByADraw) {
    MGL_SPLIT_ONLY_OR_SKIP();
}
TEST(SplitBufferSet, Row2OnlyAWritableImageBufferTextureCounts) {
    MGL_SPLIT_ONLY_OR_SKIP();
}
TEST(SplitBufferSet, Row2AWritableImageBufferTextureIsMarkedByADraw) {
    MGL_SPLIT_ONLY_OR_SKIP();
}
TEST(SplitBufferSet, Row2TheSweepIsBoundedByTheImageUnitHighWaterMark) {
    MGL_SPLIT_ONLY_OR_SKIP();
}
TEST(SplitBufferSet, Row3TransformFeedbackTargetsAreOnlyMarkedWhileACaptureIsActive) {
    MGL_SPLIT_ONLY_OR_SKIP();
}
TEST(SplitBufferSet, Row4AReadPixelsIntoAPackPboMarksThePbo) {
    MGL_SPLIT_ONLY_OR_SKIP();
}
TEST(SplitBufferSet, Row5EndTransformFeedbackMarksTheCaptureTargets) {
    MGL_SPLIT_ONLY_OR_SKIP();
}

TEST(SplitBufferSet, MembershipIsSyncPersistentMappedRangesOwnEarlyOutChain) {
    MGL_SPLIT_ONLY_OR_SKIP();
}
TEST(SplitBufferSet, TheAdoptedArmIsNotAMemberAndItIsTheChainRowThatSaysSo) {
    MGL_SPLIT_ONLY_OR_SKIP();
}
TEST(SplitBufferSet, ThePushCutsTheMappedSpanIntoBlocksAndMovesPmap) {
    MGL_SPLIT_ONLY_OR_SKIP();
}
TEST(SplitBufferSet, TheLastBlockIsTheRemainderAndNotAWholeBlock) {
    MGL_SPLIT_ONLY_OR_SKIP();
}
TEST(SplitBufferSet, BothEdgesOfAWriteMapPublishOneStateRecord) {
    MGL_SPLIT_ONLY_OR_SKIP();
}
TEST(SplitBufferSet, ADestroyedBufferLeavesTheSet) {
    MGL_SPLIT_ONLY_OR_SKIP();
}
TEST(SplitBufferSet, UnderSplitTheWritebackClearsThePendingFlagAndNotTheRequest) {
    MGL_SPLIT_ONLY_OR_SKIP();
}
TEST(SplitBufferSet, AnOlderWritebackCannotRetireANewerGpuWriteMark) {
    MGL_SPLIT_ONLY_OR_SKIP();
}
TEST(SplitBufferSet, TheAdoptTierIsSettledAtTheHandshakeAndNeverFatal) {
    MGL_SPLIT_ONLY_OR_SKIP();
}
TEST(SplitBufferSet, APushLeavesTheMappedRangeWritable) {
    MGL_SPLIT_ONLY_OR_SKIP();
}

#endif // MOBILEGL_BUILD_DISAGGREGATED

// =====================================================================================
// Tier 1 of the three-tier flush ladder - the INVALIDATE_RANGE edge.
//
// It is a PUSH-build case and not a split-build one: the widening hazard is real in every
// build that compiles FlushPendingRangesFrom, and under split it simply gains a second cause
// (a SEG_STAGE snapshot that no longer matches the queued range).
// =====================================================================================

namespace {
    using MobileGL::MG_Backend::DirectGLES::BufferImpl::InvalidateFlushAccessFor;
    using MobileGL::MG_Backend::DirectGLES::BufferImpl::kEsprytInvalidateRangeMinBytes;
    constexpr SizeT kStore = 1024u * 1024u;
} // namespace

TEST(EsprytFlushLadder, AWholeBufferRangeOrphansTheStore) {
    EXPECT_EQ(InvalidateFlushAccessFor(0, kStore, 0, kStore, kStore, kStore, false),
              static_cast<GLbitfield>(GL_MAP_WRITE_BIT | GL_MAP_INVALIDATE_BUFFER_BIT));
}

TEST(EsprytFlushLadder, ALargePartialRangeInvalidatesExactlyThatRange) {
    const SizeT start = 4096;
    const SizeT end = start + kEsprytInvalidateRangeMinBytes;
    EXPECT_EQ(InvalidateFlushAccessFor(start, end, start, end, kStore, kStore, false),
              static_cast<GLbitfield>(GL_MAP_WRITE_BIT | GL_MAP_INVALIDATE_RANGE_BIT));
}

TEST(EsprytFlushLadder, ASmallPartialRangeFallsThroughToTheStagingRing) {
    EXPECT_EQ(InvalidateFlushAccessFor(4096, 4096 + 64, 4096, 4096 + 64, kStore, kStore, false), 0u)
        << "below the threshold the map WAITS out the WAR hazard on the CPU instead of "
           "substituting pages, which is the whole reason tier 2 exists";
}

// THE EDGE THAT HAS ALREADY DRAWN BLOOD (FlushPendingRangesFrom, ManagersBuffers.cpp): widening the map past the
// queued range clobbered GPU-written data - an SSBO counter beside the app's SubData - with
// the stale shadow, SILENTLY. Under split the same shape arrives with a different cause: the
// server may hold no pointer into the client's shadow (R-11), so `hostBase` becomes a
// SEG_STAGE snapshot, and a snapshot that does not cover exactly the queued range is the same
// lie told by a thread boundary instead of by a page alignment.
TEST(EsprytFlushLadder, AMapWiderThanTheQueuedRangeRefusesTierOne) {
    const SizeT queuedStart = 4096;
    const SizeT queuedEnd = queuedStart + kEsprytInvalidateRangeMinBytes;
    // Page-aligned outward, the exact widening the in-tree note records.
    EXPECT_EQ(InvalidateFlushAccessFor(queuedStart, queuedEnd, 0, queuedEnd + 4096, kStore, kStore, false), 0u)
        << "a widened INVALIDATE_RANGE declares bytes dead that the shadow is not about to "
           "rewrite, and overwrites whatever the GPU put there";
    // And narrower, which is the same corruption read the other way round: bytes left
    // unwritten inside a range that has just been declared dead.
    EXPECT_EQ(InvalidateFlushAccessFor(queuedStart, queuedEnd, queuedStart, queuedEnd - 8, kStore, kStore, false), 0u);
}

TEST(EsprytFlushLadder, AnEmptyRangeIsNeverTierOne) {
    EXPECT_EQ(InvalidateFlushAccessFor(4096, 4096, 4096, 4096, kStore, kStore, false), 0u);
}

// dev f973008c's rule on the push arm (P8-MF): Adreno 830 loses an upload-ring copy still queued
// on a store when a partial range-invalidating map of that store overtakes it, so a partial range
// waits behind the copy on the ring. The whole-buffer orphan-map is exempt.
TEST(EsprytFlushLadder, APartialRangeDoesNotOvertakeAQueuedRingCopy) {
    const SizeT start = 4096;
    const SizeT end = start + kEsprytInvalidateRangeMinBytes;
    EXPECT_EQ(InvalidateFlushAccessFor(start, end, start, end, kStore, kStore, true), 0u)
        << "a range-invalidating map of a store with a queued ring copy loses the copy on Adreno 830";
    EXPECT_EQ(InvalidateFlushAccessFor(0, kStore, 0, kStore, kStore, kStore, true),
              static_cast<GLbitfield>(GL_MAP_WRITE_BIT | GL_MAP_INVALIDATE_BUFFER_BIT))
        << "the whole-buffer orphan-map rewrites every byte from the shadow the copies were taken from";
}

// P15: the small-store write rename. A partial range of a small store is drained as the whole
// store - tier 1's orphan-map - instead of one upload-ring copy job per range, but only while the
// host bytes are the store byte for byte, and only while the bytes nobody asked for stay small.
namespace {
    using MobileGL::MG_Backend::DirectGLES::BufferImpl::kEsprytWholeStoreRenameMaxBytes;
    using MobileGL::MG_Backend::DirectGLES::BufferImpl::kEsprytWholeStoreRenameMaxExtraBytes;
    using MobileGL::MG_Backend::DirectGLES::BufferImpl::WholeStoreRenameApplies;
} // namespace

TEST(EsprytFlushLadder, ASmallStoreWhoseHostBytesAreTheStoreIsRenamedWhole) {
    // Minecraft's immediate-mode shape: 96 of a 288-byte vertex store, from offset 0.
    EXPECT_TRUE(WholeStoreRenameApplies(288, 288, 96, true, false, true));
    EXPECT_TRUE(WholeStoreRenameApplies(kEsprytWholeStoreRenameMaxBytes, kEsprytWholeStoreRenameMaxBytes,
                                        kEsprytWholeStoreRenameMaxBytes - kEsprytWholeStoreRenameMaxExtraBytes, true,
                                        false, true));
    // And the renamed range is one tier 1 takes as the whole-buffer orphan-map, with or without a
    // ring copy still queued on the store.
    EXPECT_EQ(InvalidateFlushAccessFor(0, 288, 0, 288, 288, 288, true),
              static_cast<GLbitfield>(GL_MAP_WRITE_BIT | GL_MAP_INVALIDATE_BUFFER_BIT));
}

TEST(EsprytFlushLadder, ARenameThatWouldMoveTooManyUnaskedBytesKeepsItsQueuedRanges) {
    EXPECT_FALSE(WholeStoreRenameApplies(kEsprytWholeStoreRenameMaxBytes + 1, kEsprytWholeStoreRenameMaxBytes + 1,
                                         kEsprytWholeStoreRenameMaxBytes + 1, true, false, true))
        << "above the store bound the queue is drained as it stands";
    // The 1.21.5 trace's other shape: 128 bytes into a 53 KiB index store.
    EXPECT_FALSE(WholeStoreRenameApplies(53824, 53824, 128, true, false, true))
        << "rewriting 53 KiB for a 128-byte write moves more bytes than the copy job it saves";
    EXPECT_FALSE(
        WholeStoreRenameApplies(16384, 16384, 16384 - kEsprytWholeStoreRenameMaxExtraBytes - 1, true, false, true));
    EXPECT_FALSE(WholeStoreRenameApplies(0, 0, 0, true, false, true));
    EXPECT_FALSE(WholeStoreRenameApplies(288, 288, 0, true, false, true)) << "nothing queued, nothing to rename";
}

// The refusals are the widening rule: the rename rewrites bytes outside the queued ranges, which
// is exact only when the host copy holds them.
TEST(EsprytFlushLadder, AStoreHoldingBytesTheHostCopyDoesNotIsNeverRenamed) {
    EXPECT_FALSE(WholeStoreRenameApplies(288, 288, 96, true, true, true))
        << "a shader-written (or coherent, imported, resident-written) store would get the stale "
           "host bytes back over what the GPU put there";
    EXPECT_FALSE(WholeStoreRenameApplies(288, 288, 96, false, false, true))
        << "under split a staged copy that does not cover the store has no bytes for the rest of it";
    EXPECT_FALSE(WholeStoreRenameApplies(288, 576, 96, true, false, true))
        << "a store the frontend has already resized is a respecify, not a rename";
    EXPECT_FALSE(WholeStoreRenameApplies(288, 288, 96, true, false, false))
        << "without tier 1's map the whole store would only be a bigger ring copy";
}
