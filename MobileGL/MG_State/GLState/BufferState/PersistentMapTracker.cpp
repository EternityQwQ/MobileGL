// MobileGL - MobileGL/MG_State/GLState/BufferState/PersistentMapTracker.cpp
// Copyright (c) 2025-2026 MobileGL-Dev
// Licensed under the GNU Lesser General Public License v3.0:
//   https://www.gnu.org/licenses/gpl-3.0.txt
//   https://www.gnu.org/licenses/lgpl-3.0.txt
// SPDX-License-Identifier: LGPL-3.0-only
// End of Source File Header

#include "PersistentMapTracker.h"
#include <MG_Pipe/PipeSessionFail.h>
#include <MG_Pipe/PipeClientSeam.h>

#include <MG_Pipe/MGPipeTypes.h>
#include <MG_State/GLState/BufferState/BufferObject.h>
#include <MG_State/GLState/Core.h>
#include <MG_State/GLState/TextureState/TextureObjectBuffer.h>
#include <MG_State/GLState/VertexArrayState/VertexArrayObject.h>
#include <MG_Util/Debug/Log.h>
#include <MG_Backend/MGPipe/PipeInputs.h>

#include <xxhash.h>

#include <Config.h>

namespace MobileGL::MG_Record {

    using MG_State::GLState::BufferObject;

    PersistentMapTracker& PersistentMapTracker::Instance() {
        // Leaked on purpose, once, like every other role-local singleton: a buffer's
        // destructor runs from exit handlers after this translation unit's globals are gone.
        static PersistentMapTracker* instance = new PersistentMapTracker{};
        return *instance;
    }

    Bool PersistentMapTracker::PushIsArmed() {
        return MG_Config::DataArmIsRecord();
    }

    Bool PersistentMapTracker::OnServerRole() {
        return MG_Pipe::MGPipeServerArm();
    }

    Bool PersistentMapTracker::IsLivePersistentMap(const BufferObject& buffer) {
        if (!buffer.IsMapped()) return false;
        // A GPU-resident map writes the store itself and has nothing to ship.
        if (buffer.IsBackendPersistentMapped()) return false;
        const auto access = buffer.GetMappingAccess();
        if (!(access & BufferMappingAccessBit::Persistent)) return false;
        if (!(access & BufferMappingAccessBit::Write)) return false;
        // FLUSH_EXPLICIT writes announce themselves through resource_flush_range.
        if (access & BufferMappingAccessBit::FlushExplicit) return false;
        const auto range = buffer.GetMappedRange();
        return range.start < range.end;
    }

    void PersistentMapTracker::NoteMapStateChanged(BufferObject& buffer) {
        const Uint64 key = buffer.GetLifetimeId();
        if (IsLivePersistentMap(buffer) && !MG_Pipe::MGPipeClientDeviceLost()) {
            m_livePersistentMaps[key] = &buffer;
            return;
        }
        m_livePersistentMaps.erase(key);
    }

    void PersistentMapTracker::Forget(const BufferObject& buffer) {
        const Uint64 key = buffer.GetLifetimeId();
        m_livePersistentMaps.erase(key);
        m_blockHashes.erase(key);
    }

    void PersistentMapTracker::ForgetEndedSession() {
        m_livePersistentMaps.clear();
        m_blockHashes.clear();
    }

    void PersistentMapTracker::ClearForTest() {
        ForgetEndedSession();
        ResetCountersForTest();
    }

    void PersistentMapTracker::PushBlocksFor(BufferObject& buffer) {
        if (!PushIsArmed()) return;
        if (OnServerRole()) {
            MG_Pipe::MGPipeRecordFail(MG_Pipe::MGFatalFamily::RoleViolation,
                                      "MGPipe: Fatal{RoleViolation, \"PushBlocksFor\"} - the persistent-map "
                                      "producer belongs to the client; the server consumes transported bytes");
        }
        PushBlocksForChecked(buffer);
    }

    void PersistentMapTracker::PushBlocksForChecked(BufferObject& buffer) {
        // Re-checked rather than trusted: a member that was adopted, unmapped or redefined
        // must be dropped instead of read through a stale base.
        if (!IsLivePersistentMap(buffer)) {
            Forget(buffer);
            return;
        }

        constexpr Uint64 blockBytes = BlockBytes();
        const auto range = buffer.GetMappedRange();
        const Uint64 begin = static_cast<Uint64>(range.start);
        const Uint64 end = static_cast<Uint64>(range.end);

        // Hash suppression ships only blocks whose content changed since the previous push.
        // A remap or a resize resets the layout and forces one full push.
        BlockHashState* state = nullptr;
        const Uint8* shadow = nullptr;
        if (MG_Config::RecordArm.PersistentHashSuppress != 0) {
            shadow = buffer.MappedData();
            if (shadow != nullptr) {
                state = &m_blockHashes[buffer.GetLifetimeId()];
                const Uint64 blockCount = (end - begin + blockBytes - 1) / blockBytes;
                if (state->begin != begin || state->end != end || state->hashes.size() != blockCount) {
                    *state = {};
                    state->begin = begin;
                    state->end = end;
                    state->hashes.assign(static_cast<SizeT>(blockCount), 0);
                }
            }
        }

        SizeT blockIndex = 0;
        for (Uint64 at = begin; at < end; at += blockBytes, ++blockIndex) {
            const Uint64 length = (end - at) < blockBytes ? (end - at) : blockBytes;
            if (state != nullptr) {
                const Uint64 hash = XXH3_64bits(shadow + at, static_cast<size_t>(length));
                if (hash == state->hashes[blockIndex]) continue;
                state->hashes[blockIndex] = hash;
            }
            buffer.PushMappedSpanBlock(static_cast<SizeT>(at), static_cast<SizeT>(length));
            ++m_blocksPushed;
            m_bytesPushed += length;
        }
    }

    void PersistentMapTracker::PushAllMembers() {
        if (!PushIsArmed()) return;
        if (OnServerRole()) {
            MG_Pipe::MGPipeRecordFail(MG_Pipe::MGFatalFamily::RoleViolation,
                                      "MGPipe: Fatal{RoleViolation, \"PushAllMembers\"} - the persistent-map "
                                      "producer belongs to the client; the server consumes transported bytes");
        }
        if (m_livePersistentMaps.empty()) return;
        // Copied first: PushBlocksFor can erase its own entry, and the map invalidates on erase.
        Vector<BufferObject*> members;
        members.reserve(m_livePersistentMaps.size());
        for (const auto& entry : m_livePersistentMaps)
            members.push_back(entry.second);
        for (BufferObject* buffer : members) {
            if (buffer != nullptr) PushBlocksForChecked(*buffer);
        }
    }

    void PersistentMapTracker::PushDrawConsumers() {
        if (!PushIsArmed()) return;
        if (OnServerRole()) {
            MG_Pipe::MGPipeRecordFail(MG_Pipe::MGFatalFamily::RoleViolation,
                                      "MGPipe: Fatal{RoleViolation, \"PushDrawConsumers\"} - the persistent-map "
                                      "producer belongs to the client; the server consumes transported bytes");
        }
        if (m_livePersistentMaps.empty()) return;

        // A draw or dispatch can only read the buffers its own bindings name. Pushing every
        // member at every draw would rescan arenas the verb can never touch.
        Vector<BufferObject*> consumers;
        const auto consume = [this, &consumers](BufferObject* buffer) {
            if (buffer == nullptr) return;
            if (m_livePersistentMaps.count(buffer->GetLifetimeId()) == 0) return;
            for (const BufferObject* existing : consumers) {
                if (existing == buffer) return;
            }
            consumers.push_back(buffer);
        };

        if (const auto& ctx = MG_State::pGLContext) {
            if (const auto& vao = ctx->GetBoundVertexArray()) {
                for (Uint i = 0; i < MG_Pipe::kMGPipeMaxVertexAttribs; ++i) {
                    const auto& attrib = vao->GetAttribute(i);
                    if (attrib.Enabled && attrib.Buffer != nullptr) {
                        consume(attrib.Buffer.get());
                    }
                }
                if (const auto& element = vao->GetIndexBufferBindingSlot().GetBoundObject()) {
                    consume(element.get());
                }
            }
            static constexpr BufferTarget kIndexedTargets[] = {
                BufferTarget::Uniform,       BufferTarget::ShaderStorage,
                BufferTarget::AtomicCounter, BufferTarget::TransformFeedback,
                BufferTarget::CopyRead,      BufferTarget::CopyWrite,
                BufferTarget::Query,         BufferTarget::Texture};
            for (const BufferTarget target : kIndexedTargets) {
                const SizeT count = ctx->GetBufferBindingPointCount(target);
                for (SizeT i = 0; i < count; ++i) {
                    if (const auto& bound = ctx->GetBufferBindingPoint(target, i).GetBoundObject()) {
                        consume(bound.get());
                    }
                }
            }
            static constexpr BufferTarget kSlotTargets[] = {BufferTarget::DrawIndirect, BufferTarget::DispatchIndirect,
                                                            BufferTarget::Parameter};
            for (const BufferTarget target : kSlotTargets) {
                if (const auto& bound = ctx->GetBufferBindingSlot(target).GetBoundObject()) {
                    consume(bound.get());
                }
            }
            // A buffer texture is read through a texture unit, never through a buffer binding.
            const Int maxUnit = ctx->GetMaxTouchedTextureUnit();
            for (Int unit = 0; unit <= maxUnit; ++unit) {
                const auto& texture =
                    ctx->GetTextureUnitObject(unit).GetBindingSlot(TextureTarget::TextureBuffer).GetBoundObject();
                if (texture == nullptr || texture->GetStorageType() != TextureStorageType::Buffer) {
                    continue;
                }
                auto* bufferTexture = static_cast<MG_State::GLState::TextureObjectBuffer*>(texture.get());
                if (const auto& backing = bufferTexture->GetBufferBindingSlot().GetBoundObject()) {
                    consume(backing.get());
                }
            }
        }

        for (BufferObject* buffer : consumers) {
            PushBlocksForChecked(*buffer);
        }
    }

    void PushPersistentMapsBeforeVerb() {
        PersistentMapTracker::Instance().PushAllMembers();
    }

} // namespace MobileGL::MG_Record
