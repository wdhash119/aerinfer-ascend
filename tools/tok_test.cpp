// tools/tok_test.cpp — tokenizer check: encode stdin text and print ids/tokens.
#include "proto/artifact/gguf.h"
#include "proto/runtime/tokenizer.h"

#include <cstdio>
#include <iostream>
#include <sstream>
#include <string>

using namespace proto;

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: aerinfer-tok-test <model.gguf> < input-text\n");
        return 1;
    }
    artifact::GgufFile f;
    f.open(argv[1]);
    runtime::BpeTokenizer tok;
    tok.load_from_gguf(f);
    std::ostringstream ss;
    ss << std::cin.rdbuf();
    const std::string text = ss.str();
    auto ids = tok.encode(text, false);
    std::printf("n=%zu\n", ids.size());
    for (size_t i = 0; i < ids.size(); ++i) std::printf("%s%d", i ? " " : "", ids[i]);
    std::printf("\n");
    for (size_t i = 0; i < ids.size(); ++i) {
        std::string s = tok.decode_token(ids[i]);
        for (char& c : s) {
            if (c == '\n') { c = ' '; }
        }
        std::printf("[%d]='%s'\n", ids[i], s.c_str());
    }
    return 0;
}
