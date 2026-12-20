// proto/runtime/tokenizer.h — GGUF-direct ByteLevel BPE tokenizer for Qwen4.
#pragma once

#include "proto/common.h"
#include "proto/artifact/gguf.h"

#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace proto::runtime {

// ByteLevel BPE tokenizer reading vocab/merges directly from GGUF metadata:
//   tokenizer.ggml.tokens  = [...]   (id == index; special tokens at the tail)
//   tokenizer.ggml.merges  = [...]   ("a b" pairs, in merge priority order)
//
// Implements: special-token matching, the Qwen pretokenization regex, the GPT-2
// ByteLevel alphabet (byte <-> printable-unicode-char), BPE merges by rank.
class BpeTokenizer {
public:
    void load_from_gguf(const artifact::GgufFile& file);

    // Encode text to token ids (special tokens recognised, pretokenized).
    std::vector<int> encode(const std::string& text, bool add_bos = false) const;

    // Decode token ids back to text.
    std::string decode(const std::vector<int>& ids) const;

    // Decode a single token (streaming).
    std::string decode_token(int id) const;

    uint32_t vocab_size() const { return static_cast<uint32_t>(vocab_.size()); }
    uint32_t bos_id() const { return bos_id_; }
    uint32_t eos_id() const { return eos_id_; }

    static char byte_to_char(unsigned char b);
    static unsigned char char_to_byte(char c);

private:
    std::vector<std::string> vocab_;                     // id -> token string
    std::unordered_map<std::string, int> token_to_id_;   // token string -> id
    std::vector<std::pair<std::string, int>> specials_;  // special token strings (longest first)

    // GPT-2 ByteLevel alphabet: byte <-> UTF-8 string of one code point.
    std::array<std::string, 256> byte_to_str_;
    std::array<int, 256> byte_token_id_{};
    std::unordered_map<std::string, unsigned char> str_to_byte_;

    // (a << 32 | b) -> merge rank
    std::unordered_map<uint64_t, int> pair_rank_;
    uint32_t bos_id_ = 0;
    uint32_t eos_id_ = 0;

    void build_byte_alphabet();
    size_t next_piece(const std::string& text, size_t pos) const;
    int match_special(const std::string& text, size_t pos, size_t* len) const;
    std::vector<int> bpe_piece(const std::string& piece) const;
    std::vector<int> encode_plain(const std::string& seg) const;
};

}  // namespace proto::runtime
