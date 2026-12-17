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
//                 conversations that hold images; text conversations stay.
//
// A change of the token ids' template, or of the prompt a front end renders, needs no number: prompts are matched by their ids.
#pragma once
#include <cstdint>

namespace model::cachever {

// What a start does with a conversation when the file's image-encoder number is not this build's: one that holds images goes, a text conversation stays.
inline bool survives_encoder(bool encoder_differs, bool holds_images) { return !encoder_differs || !holds_images; }

constexpr uint32_t kCacheFormat = 1;
constexpr uint32_t kModelResults = 1;
constexpr uint32_t kImageEncoder = 1;

}  // namespace model::cachever
