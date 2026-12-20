// proto/runtime/tokenizer.cpp — ByteLevel BPE tokenizer (GGUF-direct, Qwen4).
#include "proto/runtime/tokenizer.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace proto::runtime {

namespace {

std::string utf8_of(uint32_t cp) {
    std::string s;
    if (cp < 0x80) {
        s.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        s.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return s;
}

// Decode one UTF-8 code point at text[i]; returns the byte length consumed.
size_t utf8_len(const std::string& text, size_t i, uint32_t* cp_out = nullptr) {
    const unsigned char c = static_cast<unsigned char>(text[i]);
    size_t l = 1;
    uint32_t cp = c;
    if (c >= 0xF0) { l = 4; cp = c & 0x07; }
    else if (c >= 0xE0) { l = 3; cp = c & 0x0F; }
    else if (c >= 0xC0) { l = 2; cp = c & 0x1F; }
    l = std::min<size_t>(l, text.size() - i);
    for (size_t k = 1; k < l; ++k) cp = (cp << 6) | (text[i + k] & 0x3F);
    if (cp_out) *cp_out = cp;
    return l;
}

inline bool cp_is_space(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f';
}
inline bool cp_is_letter(uint32_t cp) {
    if (cp < 128) return (cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z');
    return true;  // treat non-ASCII as letter/mark (covers CJK, accents)
}
inline bool cp_is_digit(uint32_t cp) { return cp >= '0' && cp <= '9'; }

}  // namespace

// GPT-2 ByteLevel alphabet: printable bytes map to themselves; the rest map to
// code points starting at 256.
static void build_alphabet(std::array<std::string, 256>& byte_to_str,
                           std::unordered_map<std::string, unsigned char>& str_to_byte) {
    std::vector<int> bs;
    for (int b = 33; b <= 126; ++b) bs.push_back(b);
    for (int b = 161; b <= 172; ++b) bs.push_back(b);
    for (int b = 174; b <= 255; ++b) bs.push_back(b);
    std::vector<int> cs = bs;
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
            bs.push_back(b);
            cs.push_back(256 + n);
            ++n;
        }
    }
    for (size_t i = 0; i < bs.size(); ++i) {
        byte_to_str[static_cast<size_t>(bs[i])] = utf8_of(static_cast<uint32_t>(cs[i]));
    }
    str_to_byte.clear();
    for (size_t i = 0; i < bs.size(); ++i) {
        str_to_byte[utf8_of(static_cast<uint32_t>(cs[i]))] = static_cast<unsigned char>(bs[i]);
    }
}

char BpeTokenizer::byte_to_char(unsigned char b) {
    static std::array<std::string, 256> t{};
    static bool built = false;
    if (!built) {
        std::unordered_map<std::string, unsigned char> rev;
        build_alphabet(t, rev);
        built = true;
    }
    return t[b].empty() ? static_cast<char>(b) : t[b][0];
}

unsigned char BpeTokenizer::char_to_byte(char c) {
    static std::unordered_map<std::string, unsigned char> rev;
    static std::array<std::string, 256> t{};
    static bool built = false;
    if (!built) {
        build_alphabet(t, rev);
        built = true;
    }
    auto it = rev.find(std::string(1, c));
    return it == rev.end() ? static_cast<unsigned char>(c) : it->second;
}

void BpeTokenizer::build_byte_alphabet() { build_alphabet(byte_to_str_, str_to_byte_); }

void BpeTokenizer::load_from_gguf(const artifact::GgufFile& file) {
    const auto& tokens = file.kv_array("tokenizer.ggml.tokens");
    if (tokens.empty()) throw std::runtime_error("tokenizer: no tokenizer.ggml.tokens in GGUF");
    vocab_.clear();
    vocab_.reserve(tokens.size());
    for (const auto& t : tokens) {
        if (!t.is_string()) throw std::runtime_error("tokenizer: bad token entry");
        vocab_.push_back(t.as_string());
    }
    token_to_id_.clear();
    token_to_id_.reserve(vocab_.size() * 2);
    for (int i = 0; i < static_cast<int>(vocab_.size()); ++i) {
        token_to_id_.emplace(vocab_[i], i);
    }

    build_byte_alphabet();
    for (int b = 0; b < 256; ++b) {
        auto it = token_to_id_.find(byte_to_str_[static_cast<size_t>(b)]);
        byte_token_id_[static_cast<size_t>(b)] = (it != token_to_id_.end()) ? it->second : -1;
    }

    // Special tokens: tokenizer.ggml.token_type 3 (control) / 4 (user defined).
    specials_.clear();
    const auto& ttypes = file.kv_array("tokenizer.ggml.token_type");
    for (size_t i = 0; i < vocab_.size(); ++i) {
        int tt = 0;
        if (i < ttypes.size() && ttypes[i].is_number()) {
            tt = static_cast<int>(ttypes[i].as_number());
        }
        if (tt == 3 || tt == 4) specials_.emplace_back(vocab_[i], static_cast<int>(i));
    }
    if (specials_.empty()) {
        for (size_t i = 0; i < vocab_.size(); ++i) {
            const auto& s = vocab_[i];
            if (s.size() >= 3 && s.front() == '<' && s.back() == '>') {
                specials_.emplace_back(s, static_cast<int>(i));
            }
        }
    }
    std::sort(specials_.begin(), specials_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

    // Merges: "a b" pairs in priority order -> (a_id, b_id) -> rank.
    pair_rank_.clear();
    const auto& merges = file.kv_array("tokenizer.ggml.merges");
    pair_rank_.reserve(merges.size() * 2);
    for (size_t r = 0; r < merges.size(); ++r) {
        if (!merges[r].is_string()) continue;
        auto parts = proto::split(merges[r].as_string(), ' ');
        if (parts.size() != 2) continue;
        auto ia = token_to_id_.find(parts[0]);
        auto ib = token_to_id_.find(parts[1]);
        if (ia == token_to_id_.end() || ib == token_to_id_.end()) continue;
        const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(ia->second)) << 32) |
                             static_cast<uint32_t>(ib->second);
        pair_rank_[key] = static_cast<int>(r);
    }

    // Special token ids.
    const Json* bos = file.kv("tokenizer.ggml.bos_token_id");
    if (bos && bos->is_number()) bos_id_ = static_cast<uint32_t>(bos->as_int());
    const Json* eos = file.kv("tokenizer.ggml.eos_token_id");
    if (eos && eos->is_number()) eos_id_ = static_cast<uint32_t>(eos->as_int());

    LOG_INFO("tokenizer: loaded " + std::to_string(vocab_.size()) + " tokens, " +
             std::to_string(pair_rank_.size()) + " merges, " +
             std::to_string(specials_.size()) + " specials");
}

int BpeTokenizer::match_special(const std::string& text, size_t pos, size_t* len) const {
    for (const auto& sp : specials_) {
        const std::string& s = sp.first;
        if (text.size() - pos >= s.size() && text.compare(pos, s.size(), s) == 0) {
            *len = s.size();
            return sp.second;
        }
    }
    return -1;
}

// One pretokenized piece starting at `pos` (Qwen regex approximation).
size_t BpeTokenizer::next_piece(const std::string& text, size_t pos) const {
    const size_t n = text.size();
    if (pos >= n) return 0;

    // 1) contraction (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if (text[pos] == '\'') {
        static const char* kCont[] = {"re", "ve", "ll", "s", "t", "m", "d"};
        for (const char* c : kCont) {
            const size_t l = std::strlen(c);
            if (pos + 1 + l > n) continue;
            bool ok = true;
            for (size_t k = 0; k < l; ++k) {
                char x = text[pos + 1 + k];
                if (x >= 'A' && x <= 'Z') x = static_cast<char>(x - 'A' + 'a');
                if (x != c[k]) { ok = false; break; }
            }
            if (ok) return 1 + l;
        }
    }

    // 2) [^\r\n\p{L}\p{N}]? [\p{L}\p{M}]+
    {
        uint32_t cp0 = 0;
        size_t l0 = utf8_len(text, pos, &cp0);
        size_t i = pos;
        bool started = false;
        if (!(cp0 == '\r' || cp0 == '\n') && !cp_is_letter(cp0) && !cp_is_digit(cp0)) {
            // optional one prefix char, only if a letter follows
            if (pos + l0 < n) {
                uint32_t cp1 = 0;
                utf8_len(text, pos + l0, &cp1);
                if (cp_is_letter(cp1)) {
                    i = pos + l0;
                    started = true;
                }
            }
        }
        if (!started && cp_is_letter(cp0)) {
            i = pos;
            started = true;
        }
        if (started) {
            while (i < n) {
                uint32_t cp = 0;
                const size_t l = utf8_len(text, i, &cp);
                if (!cp_is_letter(cp)) break;
                i += l;
            }
            return i - pos;
        }
    }

    // 3) \p{N} (single digit)
    {
        uint32_t cp = 0;
        const size_t l = utf8_len(text, pos, &cp);
        if (cp_is_digit(cp)) return l;
    }

    // 4) " ?" [^\s\p{L}\p{M}\p{N}]+ [\r\n]*
    {
        size_t i = pos;
        if (text[i] == ' ') ++i;
        const size_t start = i;
        while (i < n) {
            uint32_t cp = 0;
            const size_t l = utf8_len(text, i, &cp);
            if (cp_is_space(cp) || cp_is_letter(cp) || cp_is_digit(cp)) break;
            i += l;
        }
        if (i > start) {
            while (i < n && (text[i] == '\r' || text[i] == '\n')) ++i;
            return i - pos;
        }
    }

    // 5/6/7) whitespace runs
    {
        size_t i = pos;
        while (i < n) {
            uint32_t cp = 0;
            const size_t l = utf8_len(text, i, &cp);
            if (!cp_is_space(cp)) break;
            i += l;
        }
        if (i > pos) {
            // \s*[\r\n]+ : stop at the end of the first newline run
            size_t nl = std::string::npos;
            for (size_t k = pos; k < i; ++k) {
                if (text[k] == '\n' || text[k] == '\r') { nl = k; break; }
            }
            if (nl != std::string::npos) {
                size_t e = nl;
                while (e < i && (text[e] == '\n' || text[e] == '\r')) ++e;
                return e - pos;
            }
            return i - pos;
        }
    }

    // fallback: one code point
    return utf8_len(text, pos);
}

std::vector<int> BpeTokenizer::bpe_piece(const std::string& piece) const {
    std::vector<int> sym;
    sym.reserve(piece.size());
    for (unsigned char b : piece) {
        const int id = byte_token_id_[static_cast<size_t>(b)];
        if (id >= 0) sym.push_back(id);
    }
    while (sym.size() > 1) {
        int best_rank = std::numeric_limits<int>::max();
        size_t best_i = 0;
        for (size_t i = 0; i + 1 < sym.size(); ++i) {
            const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(sym[i])) << 32) |
                                 static_cast<uint32_t>(sym[i + 1]);
            auto it = pair_rank_.find(key);
            if (it != pair_rank_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_i = i;
            }
        }
        if (best_rank == std::numeric_limits<int>::max()) break;
        const std::string merged = vocab_[static_cast<size_t>(sym[best_i])] +
                                   vocab_[static_cast<size_t>(sym[best_i + 1])];
        auto it = token_to_id_.find(merged);
        if (it == token_to_id_.end()) break;
        sym[best_i] = it->second;
        sym.erase(sym.begin() + static_cast<long>(best_i) + 1);
    }
    return sym;
}

std::vector<int> BpeTokenizer::encode_plain(const std::string& seg) const {
    std::vector<int> ids;
    size_t i = 0;
    while (i < seg.size()) {
        const size_t len = next_piece(seg, i);
        if (len == 0) {
            ++i;
            continue;
        }
        auto part = bpe_piece(seg.substr(i, len));
        ids.insert(ids.end(), part.begin(), part.end());
        i += len;
    }
    return ids;
}

std::vector<int> BpeTokenizer::encode(const std::string& text, bool add_bos) const {
    std::vector<int> ids;
    if (add_bos && bos_id_ != 0) ids.push_back(static_cast<int>(bos_id_));

    // Added tokens are matched before pretokenization: split the text on the
    // earliest occurrence of any special token, encode the gaps as plain BPE.
    size_t i = 0;
    const size_t n = text.size();
    while (i < n) {
        size_t best_pos = std::string::npos;
        size_t best_len = 0;
        int best_id = -1;
        for (const auto& sp : specials_) {
            const size_t p = text.find(sp.first, i);
            if (p == std::string::npos) continue;
            if (p < best_pos || (p == best_pos && sp.first.size() > best_len)) {
                best_pos = p;
                best_len = sp.first.size();
                best_id = sp.second;
            }
        }
        if (best_id < 0) {
            auto part = encode_plain(text.substr(i));
            ids.insert(ids.end(), part.begin(), part.end());
            break;
        }
        if (best_pos > i) {
            auto part = encode_plain(text.substr(i, best_pos - i));
            ids.insert(ids.end(), part.begin(), part.end());
        }
        ids.push_back(best_id);
        i = best_pos + best_len;
    }
    return ids;
}

std::string BpeTokenizer::decode(const std::vector<int>& ids) const {
    std::string out;
    for (int id : ids) out += decode_token(id);
    return out;
}

std::string BpeTokenizer::decode_token(int id) const {
    if (id < 0 || id >= static_cast<int>(vocab_.size())) return "";
    const std::string& s = vocab_[static_cast<size_t>(id)];
    std::string out;
    size_t i = 0;
    while (i < s.size()) {
        const size_t l = utf8_len(s, i);
        const std::string ch = s.substr(i, l);
        auto it = str_to_byte_.find(ch);
        if (it != str_to_byte_.end()) {
            out.push_back(static_cast<char>(it->second));
        } else {
            out += ch;
        }
        i += l;
    }
    return out;
}

}  // namespace proto::runtime
