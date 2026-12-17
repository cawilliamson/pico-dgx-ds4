// A session's state operation, applied by every rank in order (host only: no CUDA header, so the host tests can build the lists the server makes).
#pragma once
#include <cstdint>

namespace srv {

// A session's state operation (model.h state_*), applied by every rank in order.
enum : int32_t {
  kStSave = 1,     // state_save(h, a, b)
  kStSnapEnd,      // state_snap_end(h, a)
  kStLoad,         // state_load(h, a)
  kStRestore,      // state_restore(h, a)
  kStRestoreEnd,   // state_restore_end(h)
  kStDrop,         // state_drop(h, a)
  kStFree,         // state_free(h)
  kStCopySnaps,    // state_copy_snaps(h, a, b): h's snapshots at <= b into session a
  kStDropSnap,     // state_drop_snap(h, a)
  kStSnap,         // state_snap(h, a)
  kStSpill,        // state_spill(h)
  kStUnspill,      // state_unspill(h, a, b): at most a numbers are taken (0 means no limit; < 0 means none left, so it cuts); b > 0 means one unit of a return, the pieces below
                   // position b, at most --kv-join-pieces of them (0 means the whole conversation)
  kStSync,         // state_sync(): the last step of a planned stop: every rank waits for its writes and syncs its file
  kStReserve,      // slot_reserve(a, b, h): slot a's memory committed for b positions (the request's prompt and every token), and h
                   // numbers reserved to its image rows (0 means none); h names no session here
  kStRelease,      // slot_release(a): slot a's session has left (its state is saved first), and its memory goes back to the pool
  kStPin,          // does nothing itself; names session h, which the command's operations (and the store, when it gives chunks back) leave alone
  kStAttach,       // slot_attach(a, h, b): slot a's unit holds session h from now on (its rows are h's chunk lists, no copy); if b > 0, only what is split below position b comes back (the restart point); 0 means all
  kStFlush,        // state_flush(h): an idle session's pieces in the pool that have no image get one
  kStDiskSize,     // state_disk_resize(a * 64 KiB): the disk tier's file is resized to that length (the dashboard's SSD size)
  kStFactor,       // set_slot_factor(a, b): slot a rotates with YaRN factor b (16, 32, 64) from its next step; the store's
                   // session h (when > 0) is tagged with b (state_set_factor)
  kStUnreserve,    // slot_unreserve(a): slot a's reservation is set to 0 (its request has finished, so no reservation is held for anyone)
  kStImgTake,      // image_take(h, a, b): flight h's image rows grow to a rows (the first take, or a pulling read's growth image by image:
                   // img_rows.h); slot b's reservation for them is spent (h is the flight's key, not a session, so nothing is pinned for it)
  kStImgFree,      // image_free(h): flight h's image numbers go back to the pool (h = 0 means every flight's)
  kStSplit,        // state_split(h, a): at most a of h's whole pieces become quarter slots (never evicts); names no session to pin, because the
                   // command is its own, issued by the server between requests (a command's own sessions are pinned, and a pinned one is not split)
  kStJoin,         // state_join(h, a, b): h's pieces below position a that are slots become whole numbers again, at most b numbers
                   // taken (0 means no limit) and at most --kv-join-pieces pieces; pins h as any operation does
  kStLast,         // does nothing itself; names session h, which the command's operations evict after every other session (not pinned)
  kStRide,         // the imager's ride with nothing in flight: every rank settles what the four ranks' image streams have finished
                   // and, when h > 0, queues at most a of h's plain pieces' images on its image stream; names no session to pin; the command's live
                   // list is the sessions that a request is in flight on. It is the same function that a decoding run's ride calls (split_ride)
  kStMemWatch,     // the memory watch (mem_watch.h): every rank reads MemAvailable and its heap in one host all-gather, and rank 0 keeps
                   // the four (mem_watch_view) and prints a line at each new low below the memory kept free; names no session
  kStLossy,        // model::lossy_set(a != 0): switches the expert re-route on or off on every rank alike; the server issues it between two
                   // commands, whether or not requests are in flight (the dashboard's switch); names no session
  kStPark,         // state_park(h, a, b): slot a's line holds session h at position b; its end bookmark is taken there, the line is released, and h is spilled
                   // (names session h, which is pinned; acts on slot a, which the command's slot names too)
  kStImgTrim,      // image_trim(h, a): flight h's leading image numbers whose rows are all below row a go back to the pool (a pulling read past
                   // them: img_rows.h); names no session
  kStImage,        // state_image(h, a): at most a units of session h that have no image get one now (its plain pieces, its window bookmarks, its
                   // end bookmark), and this rank's image stream is waited for before the next operation. This is the copy of a conversation that came to
                   // rest, made in the command at the end of its request (Server::rest_copy). There is no exchange between the ranks: each waits for its own stream
                   // at the same place in the same command, and the jobs are settled there
  kStClean,        // state_clean(a): about a numbers' worth of the cache at rest that has no image (the least recently used conversations that no line
                   // holds and no request runs on) are imaged now, the image stream is waited for, and the jobs are settled. This happens when a consumer was short and only
                   // uncopied cache was left (Server::give_back). It names no session itself; the command's kStPin operations name the consumer's own
                   // conversation and its fork base, which are not copied for it
  kStConv,         // state_set_conv(h, a | b << 32): session h belongs to the front end's conversation a | b << 32 (never 0); every block the store images for it
                   // records this in its head, on every rank alike. Sent once with the attach of a session made for a request, and for each kept session at a start
};
struct StateOp {
  int32_t op = 0, h = -1, a = 0, b = 0;
};

// the operations one command holds
constexpr int kMaxOps = 12;

}  // namespace srv
