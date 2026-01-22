#include "trainer.hpp"

int main(){
    cout << "Introduce size of the vocab: ";
    int size_vocab;
    cin >> size_vocab;
    std::string corpus_dir;
    cout << "Introduce corpus-txt file direction: ";
    cin >> corpus_dir;
    std::ifstream file(corpus_dir);
    std::string content((std::istreambuf_iterator<char>(file)),
                     std::istreambuf_iterator<char>());
    cout << "Corpus loaded of size : " <<  content.size() << "\n";
    string jsonSalida = "vocab.json";
    string mergesSalida = "merges.txt";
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
    voc_dic.push_back({"<mask>",i+1});
    voc_dic.push_back({"<unk>",i+2});
    voc_dic.push_back({"<s>",i+3});
    voc_dic.push_back({"</s>",i+4});
    voc_dic.push_back({"<pad>",i+5});

    jsonexport(jsonSalida, voc_dic);
    txtexport(mergesSalida, merges);


    return 0;
}
// g++ app/main_train.cpp library/utils.cpp library/trainer.cpp -I./include -o train_tokenizer -O3 -march=native -mtune=native -flto -pthread
