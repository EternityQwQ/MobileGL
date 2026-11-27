// MobileGL - MobileGL/MG_State/GLState/BufferState/PersistentMapTracker.h
// Copyright (c) 2025-2026 MobileGL-Dev
// Licensed under the GNU Lesser General Public License v3.0:
//   https://www.gnu.org/licenses/gpl-3.0.txt
//   https://www.gnu.org/licenses/lgpl-3.0.txt
// SPDX-License-Identifier: LGPL-3.0-only
// End of Source File Header

// THE BLOCK-GRANULARITY PERSISTENT-MAP PUSH.
//
// A persistent map has no per-write API call: the application writes through the pointer and
// no serial moves. When the frontend keeps a CPU shadow because the backend cannot donate
// host-visible storage, those bytes must reach the store before a verb reads it.
//
// Membership is the mapped, non-resident, persistent write map without GL_MAP_FLUSH_EXPLICIT_BIT
// and with a non-empty range. The push compares 64 KiB blocks with the hashes recorded by the
// previous push and ships only changed blocks; with hash suppression off it ships the whole
// span. It never protects application memory. A pointer returned by glMapBufferRange stays
// writable and address-stable for the whole mapping, which a signal-based write barrier cannot
// guarantee in a host that owns SIGSEGV.
//
// ORDERING IS THE CORRECTNESS PROPERTY. The push is emitted at the validate point, before the
// verb that reads the map, so the bytes the application wrote before that verb are the bytes
// the verb sees.

#pragma once
#include <Includes.h>

#include <Config.h>

namespace MobileGL::MG_State::GLState {
    class BufferObject;
} // namespace MobileGL::MG_State::GLState

namespace MobileGL::MG_Record {

    class PersistentMapTracker {
    public:
        // Client-role singleton. Leaks at exit, like every role-local singleton: a buffer's
        // destructor runs after this translation unit's globals would already be gone.
        static PersistentMapTracker& Instance();

        // The push's block size.
        static constexpr Uint64 BlockBytes() { return 64ull * 1024ull; }
        // The record arm is the only data arm.
        static Bool PushIsArmed();

        // True on the server role's thread, which must never run the client's producer: the
        // route would replace the server's staged store with client memory.
        static Bool OnServerRole();

        // SyncPersistentMappedRange's early-out chain as a predicate - the one spelling.
        static Bool IsLivePersistentMap(const MG_State::GLState::BufferObject& buffer);

        // Membership maintenance, idempotent and safe on a non-member. Called from
        // BufferObject on every event that can move the predicate: map, unmap, respecify,
        // adoption and destruction.
        void NoteMapStateChanged(MG_State::GLState::BufferObject& buffer);
        void Forget(const MG_State::GLState::BufferObject& buffer);

        // One member's whole mapped span, by block. Re-checks the predicate first, so a
        // member that stopped being one is dropped rather than pushed.
        void PushBlocksFor(MG_State::GLState::BufferObject& buffer);

        // The validate-point hook: every member, before the verb record is emitted.
        void PushAllMembers();

        // The draw and dispatch hook: the members the verb can read through its bindings.
        void PushDrawConsumers();

        SizeT MemberCount() const { return m_livePersistentMaps.size(); }
        Uint64 BlocksPushed() const { return m_blocksPushed; }
        Uint64 BytesPushed() const { return m_bytesPushed; }
        // Unit tests only: the counters are diagnostics, the set is not reset by it.
        void ResetCountersForTest() {
            m_blocksPushed = 0;
            m_bytesPushed = 0;
        }
        // Unit tests only: clears the membership and the hash cache, then the counters.
        void ClearForTest();
        // A fresh session replaces an ended one: drop every member.
        void ForgetEndedSession();

    private:
        // Per-buffer per-block xxHash64 of the client shadow. Zero hashes mean "unknown",
        // never "a block of zeros" (XXH3 of zero bytes is not zero).
        struct BlockHashState {
            Uint64 begin = 0;
            Uint64 end = 0;
            Vector<Uint64> hashes;
        };
        // Keyed on BufferObject::GetLifetimeId(), which is globally unique and never reused.
        UnorderedMap<Uint64, MG_State::GLState::BufferObject*> m_livePersistentMaps;
        UnorderedMap<Uint64, BlockHashState> m_blockHashes;
        Uint64 m_blocksPushed = 0;
        Uint64 m_bytesPushed = 0;
        // Everything of PushBlocksFor after the two role guards, for the hooks that already
        // ran them.
        void PushBlocksForChecked(MG_State::GLState::BufferObject& buffer);
    };

    // What the client's emit table calls immediately before any verb that can read a buffer
    // (draw, dispatch, readback, blit, present). It publishes the bytes the application wrote
    // through a persistent map without a call.
    void PushPersistentMapsBeforeVerb();

} // namespace MobileGL::MG_Record
