#include "tokenize.hpp"
#include <CLI/CLI.hpp>

using namespace std;

int main(int argc, char* argv[]){
    CLI::App app{"Internxt BPE Tokenizer"};
    string input;
    string vocabPath;
    string mergesPath;
    string finalPath;
    int finalSize;
    app.add_option("-i,--input", input, "Input file .txt")->required();
    app.add_option("-b,--vocab", vocabPath, "Vocab file .json")->required();
    app.add_option("-m,--merges", mergesPath, "Merges files .txt")->required();
    app.add_option("-s,--size", finalSize, "Size of output")->required();
    app.add_option("-o,--output", finalPath, "Output path")->required();
    CLI11_PARSE(app, argc, argv);
    vector<int> tokens;
    vector<float> mask;
    string texto = readTxt(input);
    bpeTokenizer(tokens, mask, texto, vocabPath, mergesPath, finalSize);
    writeTokens(finalPath,tokens, finalSize);
    return 0;
}
// g++ app/main_tk.cpp library/utils.cpp library/tokenize.cpp -I./include -o tokenizer -O3 -march=native -mtune=native -flto -pthread -licuuc -licuio
