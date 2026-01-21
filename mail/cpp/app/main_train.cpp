#include "trainer.hpp"

int main(){
    int size_vocab = 12000;
    std::ifstream file("/home/esteban/Documentos/CDTI/code/ai/mail/src/data/config/txt/corpus/wiki_en.txt");
    std::string content((std::istreambuf_iterator<char>(file)),
                     std::istreambuf_iterator<char>());
    string corpus = content.substr(0,1000000);
    cout << "Corpus loaded of size : " <<  corpus.size() << "\n";
    string jsonSalida = "vocab.json";
    string mergesSalida = "merges.txt";
    vector<string> vocabulary;
    vector<string> merges; 
    trainBPE(corpus, size_vocab, vocabulary, merges);

    map<string,int> voc_dic; 
    int sie = vocabulary.size();
    int i = 0;
    while(i<sie){
        voc_dic[vocabulary[i]] = i;
        i++;
    }
    voc_dic["<mask>"] = i+1;
    voc_dic["<unk>"] = i+2;
    voc_dic["<s>"] = i+3;
    voc_dic["</s>"] = i+4;
    voc_dic["<pad>"] = i+5;

    jsonexport(jsonSalida, voc_dic);
    txtexport(mergesSalida, merges);


    return 0;
}
// g++ myfile.cpp -o myprogram -O3 -march=native -mtune=native -flto -pthread