#include "tokenizer.h"
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <algorithm>
#include <cstdint>
#include <queue>

Tokenizer::Tokenizer() : bos_id_(1), eos_id_(2), max_token_length_(0) {}

bool Tokenizer::load(const std::string& binary_path) {
    std::ifstream file(binary_path, std::ios::binary);
    if (!file.is_open()) {
        return false;
    }

    uint32_t vocab_size = 0;
    uint32_t max_len = 0;
    file.read(reinterpret_cast<char*>(&vocab_size), sizeof(uint32_t));
    file.read(reinterpret_cast<char*>(&max_len), sizeof(uint32_t));

    if (!file.good() || vocab_size == 0) {
        return false;
    }

    max_token_length_ = max_len;
    id_to_token_.clear();
    id_to_score_.clear();
    token_to_id_.clear();

    id_to_token_.resize(vocab_size);
    id_to_score_.resize(vocab_size);

    for (uint32_t i = 0; i < vocab_size; i++) {
        float score = 0.0f;
        int32_t len = 0;
        if (!file.read(reinterpret_cast<char*>(&score), sizeof(float)) ||
            !file.read(reinterpret_cast<char*>(&len), sizeof(int32_t))) {
            return false;
        }
        if (len < 0 || len > 65536) {
            return false;
        }

        std::string piece(len, '\0');
        if (len > 0 && !file.read(&piece[0], len)) {
            return false;
        }

        id_to_token_[i] = piece;
        id_to_score_[i] = score;
        token_to_id_[piece] = static_cast<int>(i);
    }

    auto it_bos = token_to_id_.find("<s>");
    if (it_bos != token_to_id_.end()) {
        bos_id_ = it_bos->second;
    }

    auto it_eos = token_to_id_.find("</s>");
    if (it_eos != token_to_id_.end()) {
        eos_id_ = it_eos->second;
    }

    return true;
}

void Tokenizer::load_from_vocab(const std::vector<std::string>& vocab, const std::vector<float>& scores) {
    id_to_token_ = vocab;
    id_to_score_ = scores;
    token_to_id_.clear();
    max_token_length_ = 0;

    for (size_t i = 0; i < vocab.size(); i++) {
        token_to_id_[vocab[i]] = static_cast<int>(i);
        if (static_cast<int>(vocab[i].length()) > max_token_length_) {
            max_token_length_ = static_cast<int>(vocab[i].length());
        }
    }

    auto it_bos = token_to_id_.find("<s>");
    if (it_bos != token_to_id_.end()) {
        bos_id_ = it_bos->second;
    } else {
        bos_id_ = 1;
    }

    auto it_eos = token_to_id_.find("</s>");
    if (it_eos != token_to_id_.end()) {
        eos_id_ = it_eos->second;
    } else {
        eos_id_ = 2;
    }
}

std::vector<int> Tokenizer::encode(const std::string& text, bool bos, bool eos) const {
    std::vector<int> tokens;
    if (text.empty()) {
        if (bos) tokens.push_back(bos_id_);
        if (eos) tokens.push_back(eos_id_);
        return tokens;
    }

    if (bos) {
        tokens.push_back(bos_id_);
    }

    std::string sp_space = "\xe2\x96\x81";
    std::string processed_text;
    processed_text.reserve(text.size() + 3);
    processed_text += sp_space;
    for (char c : text) {
        if (c == ' ') {
            processed_text += sp_space;
        } else {
            processed_text += c;
        }
    }

    // Split into initial UTF-8 characters (matching SentencePiece BPE input) with byte fallback
    std::vector<int> initial_tokens;
    initial_tokens.reserve(processed_text.size());
    int unk_id = 0;
    auto unk_it = token_to_id_.find("<unk>");
    if (unk_it != token_to_id_.end()) {
        unk_id = unk_it->second;
    }

    for (size_t i = 0; i < processed_text.size(); ) {
        uint8_t c0 = static_cast<uint8_t>(processed_text[i]);
        size_t char_len = 1;
        if ((c0 & 0x80) == 0) char_len = 1;
        else if ((c0 & 0xE0) == 0xC0) char_len = 2;
        else if ((c0 & 0xF0) == 0xE0) char_len = 3;
        else if ((c0 & 0xF8) == 0xF0) char_len = 4;

        if (i + char_len > processed_text.size()) {
            char_len = 1;
        }

        std::string utf8_char = processed_text.substr(i, char_len);
        auto it = token_to_id_.find(utf8_char);
        if (it != token_to_id_.end()) {
            initial_tokens.push_back(it->second);
            i += char_len;
        } else {
            // Byte fallback (<0xXX>) for every byte in the codepoint
            for (size_t b = 0; b < char_len; b++) {
                uint8_t byte_val = static_cast<uint8_t>(processed_text[i + b]);
                char byte_buf[16];
                snprintf(byte_buf, sizeof(byte_buf), "<0x%02X>", byte_val);
                auto bit = token_to_id_.find(byte_buf);
                initial_tokens.push_back(bit != token_to_id_.end() ? bit->second : unk_id);
            }
            i += char_len;
        }
    }

    // O(N log N) BPE merge using doubly-linked symbol array + max-heap
    struct Symbol {
        int id;
        int prev;
        int next;
        bool active;
    };
    struct MergeCandidate {
        float score;
        int left;
        int right;
        int merged_id;
        int left_id;
        int right_id;

        bool operator<(const MergeCandidate& other) const {
            if (score != other.score) return score < other.score;
            return left > other.left;  // Tie-break deterministically left-to-right
        }
    };

    const int n = static_cast<int>(initial_tokens.size());
    std::vector<Symbol> syms(n);
    for (int idx = 0; idx < n; idx++) {
        syms[idx] = {initial_tokens[idx], idx - 1, (idx + 1 < n) ? idx + 1 : -1, true};
    }

    std::priority_queue<MergeCandidate> pq;
    std::string merged_buf;
    auto try_push_pair = [&](int left) {
        if (left < 0 || !syms[left].active) return;
        int right = syms[left].next;
        if (right < 0 || !syms[right].active) return;

        const std::string& left_str = id_to_token_[syms[left].id];
        const std::string& right_str = id_to_token_[syms[right].id];
        merged_buf.clear();
        merged_buf.reserve(left_str.size() + right_str.size());
        merged_buf.append(left_str);
        merged_buf.append(right_str);

        auto it = token_to_id_.find(merged_buf);
        if (it != token_to_id_.end()) {
            pq.push({id_to_score_[it->second], left, right, it->second, syms[left].id, syms[right].id});
        }
    };

    for (int idx = 0; idx + 1 < n; idx++) {
        try_push_pair(idx);
    }

    while (!pq.empty()) {
        MergeCandidate c = pq.top();
        pq.pop();

        if (!syms[c.left].active || !syms[c.right].active) continue;
        if (syms[c.left].next != c.right) continue;
        if (syms[c.left].id != c.left_id || syms[c.right].id != c.right_id) continue;

        syms[c.left].id = c.merged_id;
        syms[c.right].active = false;
        int next_idx = syms[c.right].next;
        syms[c.left].next = next_idx;
        if (next_idx != -1) {
            syms[next_idx].prev = c.left;
        }

        try_push_pair(syms[c.left].prev);
        try_push_pair(c.left);
    }

    if (n > 0) {
        for (int cur = 0; cur != -1; cur = syms[cur].next) {
            if (syms[cur].active) {
                tokens.push_back(syms[cur].id);
            }
        }
    }

    if (eos) {
        tokens.push_back(eos_id_);
    }

    return tokens;
}

std::string Tokenizer::decode(int token_id) const {
    if (token_id < 0 || token_id >= static_cast<int>(id_to_token_.size())) {
        return "";
    }

    if (token_id == bos_id_ || token_id == eos_id_) {
        return "";
    }

    const std::string& piece = id_to_token_[token_id];

    if (piece.rfind("<0x", 0) == 0 && piece.back() == '>' && piece.length() == 6) {
        int byte_val = 0;
        if (sscanf(piece.c_str(), "<0x%02X>", &byte_val) == 1) {
            return std::string(1, static_cast<char>(byte_val));
        }
    }

    std::string result;
    std::string sp_space = "\xe2\x96\x81";
    size_t pos = 0;
    while (pos < piece.length()) {
        if (piece.substr(pos, sp_space.length()) == sp_space) {
            result += ' ';
            pos += sp_space.length();
        } else {
            result += piece[pos];
            pos++;
        }
    }

    return result;
}

std::string Tokenizer::decode(const std::vector<int>& tokens) const {
    std::string result;
    for (int t : tokens) {
        result += decode(t);
    }
    return result;
}

int Tokenizer::vocab_size() const {
    return static_cast<int>(id_to_token_.size());
}

int Tokenizer::bos_id() const {
    return bos_id_;
}

int Tokenizer::eos_id() const {
    return eos_id_;
}
