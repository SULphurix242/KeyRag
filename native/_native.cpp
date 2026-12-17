// KeyRAG native kernels (nanobind). Pure-Python fallbacks in keyrag/*.py must
// stay behaviorally identical for ASCII/English corpora; unicode edge cases
// (full-case folding, category-P punctuation beyond ASCII) may differ.
#include <nanobind/nanobind.h>

#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/unordered_map.h>
#include <nanobind/stl/unordered_set.h>
#include <nanobind/stl/vector.h>

#include <cctype>
#include <regex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace nb = nanobind;

namespace {

bool is_space_byte(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}

bool is_ascii_punct(unsigned char c) {
    static const std::string punct = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~";
    return punct.find(static_cast<char>(c)) != std::string::npos;
}

char lower_ascii(unsigned char c) {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a')
                                  : static_cast<char>(c);
}

std::string lowered(const std::string &text) {
    std::string out;
    out.reserve(text.size());
    for (unsigned char c : text) out.push_back(lower_ascii(c));
    return out;
}

// Mirrors keyrag.static_vectors._basic_tokens for ASCII text.
std::vector<std::string> basic_tokens(const std::string &text) {
    std::vector<std::string> out;
    std::string current;
    for (unsigned char raw : text) {
        unsigned char c = static_cast<unsigned char>(lower_ascii(raw));
        if (is_space_byte(c)) {
            if (!current.empty()) {
                out.push_back(current);
                current.clear();
            }
        } else if (is_ascii_punct(c)) {
            if (!current.empty()) {
                out.push_back(current);
                current.clear();
            }
            out.emplace_back(1, static_cast<char>(c));
        } else {
            current.push_back(static_cast<char>(c));
        }
    }
    if (!current.empty()) out.push_back(current);
    return out;
}

class WordPieceTokenizer {
  public:
    explicit WordPieceTokenizer(const nb::dict &vocab) {
        for (auto item : vocab) {
            vocab_[nb::cast<std::string>(item.first)] =
                nb::cast<int>(item.second);
        }
        auto it = vocab_.find("[UNK]");
        unk_id_ = it == vocab_.end() ? 1 : it->second;
    }

    std::vector<int> tokenize(const std::string &text) const {
        std::vector<int> ids;
        for (const std::string &token : basic_tokens(text)) {
            auto pieces = wordpiece(token);
            ids.insert(ids.end(), pieces.begin(), pieces.end());
        }
        return ids;
    }

    std::vector<std::vector<int>> tokenize_batch(
        const std::vector<std::string> &texts) const {
        std::vector<std::vector<int>> out;
        out.reserve(texts.size());
        for (const auto &text : texts) out.push_back(tokenize(text));
        return out;
    }

  private:
    std::vector<int> wordpiece(const std::string &token) const {
        auto whole = vocab_.find(token);
        if (whole != vocab_.end()) return {whole->second};
        std::vector<int> ids;
        size_t start = 0;
        while (start < token.size()) {
            size_t end = token.size();
            int found = -1;
            while (start < end) {
                std::string piece = (start == 0)
                                        ? token.substr(start, end - start)
                                        : "##" + token.substr(start, end - start);
                auto it = vocab_.find(piece);
                if (it != vocab_.end()) {
                    found = it->second;
                    break;
                }
                --end;
            }
            if (found < 0) return {unk_id_};
            ids.push_back(found);
            start = end;
        }
        return ids;
    }

    std::unordered_map<std::string, int> vocab_;
    int unk_id_ = 1;
};

// Mirrors ingest._candidate_terms counting (per-text term -> count).
nb::list term_counts(const std::vector<std::string> &texts,
                     const std::unordered_set<std::string> &stopwords) {
    nb::list out;
    for (const std::string &text : texts) {
        std::unordered_map<std::string, int> counts;
        size_t i = 0;
        const size_t n = text.size();
        while (i < n) {
            unsigned char c = static_cast<unsigned char>(text[i]);
            if (!(std::isalpha(c) && c < 128)) { ++i; continue; }
            size_t j = i + 1;
            while (j < n) {
                unsigned char d = static_cast<unsigned char>(text[j]);
                if (std::isalnum(d) && d < 128) ++j; else break;
            }
            std::string token = lowered(text.substr(i, j - i));
            if (token.size() >= 3 && stopwords.find(token) == stopwords.end()) {
                counts[token] += 1;
            }
            i = j;
        }
        nb::dict entry;
        for (const auto &kv : counts) entry[kv.first.c_str()] = kv.second;
        out.append(entry);
    }
    return out;
}

std::string rstrip_chars(std::string value, const char *chars) {
    while (!value.empty() &&
           std::string(chars).find(value.back()) != std::string::npos) {
        value.pop_back();
    }
    return value;
}

std::string trim_copy(const std::string &value) {
    size_t first = 0;
    while (first < value.size() && std::isspace(static_cast<unsigned char>(value[first]))) ++first;
    size_t last = value.size();
    while (last > first && std::isspace(static_cast<unsigned char>(value[last - 1]))) --last;
    return value.substr(first, last - first);
}

// Builder-token stream: [a-z][a-z0-9']+ on lowered text, keeping len>=2.
std::vector<std::string> builder_tokens(const std::string &text) {
    std::vector<std::string> out;
    size_t i = 0;
    const size_t n = text.size();
    while (i < n) {
        unsigned char c = static_cast<unsigned char>(text[i]);
        bool alpha = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
        if (!alpha) { ++i; continue; }
        size_t j = i + 1;
        while (j < n) {
            unsigned char d = static_cast<unsigned char>(text[j]);
            bool ok = (d >= 'a' && d <= 'z') || (d >= 'A' && d <= 'Z') ||
                      (d >= '0' && d <= '9') || d == '\'';
            if (!ok) break;
            ++j;
        }
        if (j - i >= 2) out.push_back(lowered(text.substr(i, j - i)));
        i = j;
    }
    return out;
}

std::vector<int> count_phrase(const std::vector<std::string> &texts,
                              const std::vector<std::string> &phrase_tokens) {
    std::vector<int> counts;
    counts.reserve(texts.size());
    for (const std::string &text : texts) {
        if (phrase_tokens.empty()) { counts.push_back(0); continue; }
        auto tokens = builder_tokens(text);
        int total = 0;
        size_t i = 0;
        while (i + phrase_tokens.size() <= tokens.size()) {
            bool match = true;
            for (size_t k = 0; k < phrase_tokens.size(); ++k) {
                if (tokens[i + k] != phrase_tokens[k]) { match = false; break; }
            }
            if (match) {
                ++total;
                i += phrase_tokens.size();
            } else {
                ++i;
            }
        }
        counts.push_back(total);
    }
    return counts;
}

}  // namespace

NB_MODULE(_native, m) {
    m.doc() = "KeyRAG native kernels (nanobind)";
    m.def("basic_tokens", &basic_tokens, nb::arg("text"));
    m.def("term_counts", &term_counts, nb::arg("texts"), nb::arg("stopwords"));
    m.def("count_phrase", &count_phrase, nb::arg("texts"), nb::arg("phrase_tokens"));
    nb::class_<WordPieceTokenizer>(m, "WordPieceTokenizer")
        .def("tokenize", &WordPieceTokenizer::tokenize, nb::arg("text"))
        .def("tokenize_batch", &WordPieceTokenizer::tokenize_batch, nb::arg("texts"));
    m.def(
        "make_wordpiece_tokenizer",
        [](nb::dict vocab) { return WordPieceTokenizer(vocab); },
        nb::arg("vocab"));
}
