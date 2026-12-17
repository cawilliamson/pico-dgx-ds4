// The three numbers that say which parts of the SSD cache a start keeps. Each is written into the file's header (file_header.h) with "counts from save
// number N", and is raised by a developer in the commit that makes the old bytes wrong. Nothing looks at the model's weights, the build or the
// users' files: a number that differs is the only reason the cache drops anything, and only what it names.
//
//  kCacheFormat   Raise it when the layout of a block, of the file header or of what a marker's record holds changes so that blocks written by
//                 the older build cannot be read (a word in the head's 512 bytes, the size of a block, the order of a zone's pages). A raised
//                 number drops everything, and the file is made anew.
//  kModelResults  Raise it when what the model computes into a cache piece changes (a kernel that makes the keys and values differently, the
//                 rotation, the compression, the weights' numerics, the abliteration): a piece written before it would answer a prompt with the
//                 old model's cache. A raised number drops everything.
//  kImageEncoder  Raise it when what the image encoder makes of an image changes (its kernels, its weights, the resize or the tiling): the
//                 results stored with a conversation's images are the old encoder's. A raised number drops the stored images and the
//                 conversations that hold images, at that start and at every later one (what was saved before the number counts from stays
//                 in the file but is not given back); text conversations stay. Raise it too when the media worker's decoding or resizing of an image changes: the
//                 same bytes then give other rows.
//
// A change of the token ids' template, or of the prompt a front end renders, needs no number: prompts are matched by their ids.
#pragma once
#include <cstdint>

namespace model::cachever {

// What a start does with a conversation that the file gives back: a text conversation stays. One that holds images stays only when this build's encoder made
// them: the file's number is this build's and the conversation's newest block was written from the number's first save on (the raise leaves the old encoder's
// blocks in the file, valid, so every later start sees them again). A conversation continued after the raise holds none of the old rows: the start that raised
// the number dropped every conversation with images, and a stored result below the number's first save is not given back either.
inline bool survives_encoder(bool encoder_differs, bool holds_images, uint64_t newest_save, uint64_t from_save) {
  return !holds_images || (!encoder_differs && newest_save >= from_save);
}

constexpr uint32_t kCacheFormat = 1;
constexpr uint32_t kModelResults = 1;
constexpr uint32_t kImageEncoder = 1;

}  // namespace model::cachever
