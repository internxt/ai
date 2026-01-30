#include "trainer.hpp"
#include <CLI/CLI.hpp>

using namespace std;

int main(int argc, char* argv[]){
    CLI::App app{"Internxt BPE Tokenizer"};
    int size_vocab;
    string corpus_dir;
    string jsonSalida = "vocab.json";
    string mergesSalida = "merges.txt";
    app.add_option("-i,--input", corpus_dir, "Input file .txt with all the corpus")->required();
    app.add_option("-s,--size", size_vocab, "Size of the vocabulary")->required();
    app.add_option("-j,--jsonout", jsonSalida, "Output path for json vocabulary");
    app.add_option("-t,--mergesout", mergesSalida, "Output path for txt Merges file");
    CLI11_PARSE(app, argc, argv);
    ifstream file(corpus_dir);
    string content((istreambuf_iterator<char>(file)),
                    istreambuf_iterator<char>());
    cout << "Corpus loaded of size : " <<  content.size() << "\n";
    vector<string> vocabulary;
    vector<string> merges; 
    trainBPE(content, size_vocab, vocabulary, merges);

    vector<pair<string,int>> voc_dic; 
    int sie = vocabulary.size();
    int i = 0;
    while(i<sie){
        pair<string, int> temp = {vocabulary[i],i};
        voc_dic.push_back(temp);
        i++;
    }
    voc_dic.push_back({"<mask>",i});
    voc_dic.push_back({"<unk>",i+1});
    voc_dic.push_back({"<s>",i+2});
    voc_dic.push_back({"</s>",i+3});
    voc_dic.push_back({"<pad>",i+4});

    vocabExport(jsonSalida, voc_dic);
    mergesExport(mergesSalida, merges);

    return 0;
}

// g++ app/main_train.cpp library/utils.cpp library/trainer.cpp -I./include -o train_tokenizer -O3 -march=native -mtune=native -flto -pthread -licuuc -licuio
