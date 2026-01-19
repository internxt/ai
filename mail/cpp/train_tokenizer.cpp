#include <iostream>
#include <fstream>
#include <algorithm>
#include <sstream>
#include <vector>
#include <string>
#include <cctype>
#include <string.h>
#include <map>
#include <utility>
#include <bits/stdc++.h>

using namespace std;

struct PairHash {
    size_t operator()(const pair<string,string>& p) const {
        return hash<string>{}(p.first) ^ (hash<string>{}(p.second) << 1);
    }
};

vector<string> PUNCTUATIONR = {"-","^",">","<"};
vector<string> PUNCTUATION = {"!",",",".","?","¿","¡",";","/","%",":","[","]","(",")","_","\\","=","+","*","&","·","@","$","#","~"};


void removeNonPrintable(string& input) {
    size_t j = 0;
    for (size_t i = 0; i < input.size(); ++i) {
        char c = input[i];
        if (isprint(static_cast<unsigned char>(c)) || c == '\n' || c == '\t') {
            input[j++] = c;
        }
    }
    input.resize(j);
}


void jsonexport(string out_file, map<string,int> vocabulary){
    ofstream file(out_file);
    file << "{\n";
    bool first = true;
    for (const auto& [key, val] : vocabulary){
        if (!first) file << ",\n";
        file << "  \"" << key << "\": " << val;
        first = false;
    }
    file << "\n}\n";
    file.close();

}


void txtexport(string out_file, vector<string> merges){
    ofstream file(out_file);
    int size = merges.size();
    for(int i=0; i<size; i++){
        file << merges[i]<< "\n";
    }
    file.close();
}


vector<string> breakSentence(string sentence) {
    stringstream ss(sentence);
    string word;
    vector<string> words;
    while (ss >> word) {
        words.push_back(word);
    }
    return words;
}


void addInitialVocab(vector<string> chars, vector<string> &vocab){
    int sizelist = chars.size();
    int j = 0;
    for(int i=0; i<sizelist; i++){
        string local = chars[i];
        if(find(vocab.begin(),vocab.end(),local) == vocab.end()){
            vocab.push_back(local);
        }
    }
    auto loc = find(vocab.begin(), vocab.end(), "</w>");
    vocab.erase(loc);
}


void replaceAB(string &text, const string& A, const string& B) {
    if (A.empty()) return;
    
    size_t pos = 0;
    while ((pos = text.find(A, pos)) != string::npos) {
        text.replace(pos, A.size(), B);
        pos += B.size();
    }
}


void findMergeAB(vector<string> &wordVector, string A, string B ){
    int i = 0;
    auto iter = wordVector.begin();
    bool go = true;
    while(go){
        if (*iter == A && *(iter+1) == B && iter+1<wordVector.end()){
            *iter = A+B;
            iter = wordVector.erase(iter+1);
        }
        else{
            iter++;
            i++;
        }
        if (i+2 > wordVector.size()){
            go = false;
        }
    }
}


vector<int> assignTokens(vector<vector<string>> brokenWords, map<string,int> vocabulary){
    vector<int> numericTokens;
    int numWords = brokenWords.size();
    for(int i=0; i<numWords; i++){
        int numTokensi = brokenWords[i].size();
        for(int j=0;j<numTokensi;j++){
            try{
                int toAdd = vocabulary.at(brokenWords[i][j]);
                numericTokens.push_back(toAdd);
            }
            catch(...){
                int toAdd = vocabulary["<UNK>"];
                numericTokens.push_back(toAdd);
            }
        }
    }
    return numericTokens;
}


void normalize(string &text){
    removeNonPrintable(text);
    replaceAB(text,"\n","");
    replaceAB(text,"""", "");
    for(int i=0;i<10;i++){
        replaceAB(text,to_string(i)," "+to_string(i)+ " ");
    }
    for(int i=0;i<PUNCTUATIONR.size();i++){
        replaceAB(text,PUNCTUATIONR[i]," "+PUNCTUATIONR[i]);
    }
    for(int i=0;i<PUNCTUATION.size();i++){
        replaceAB(text,PUNCTUATION[i]," "+PUNCTUATION[i]+" ");
    }
    transform(text.begin(), text.end(), text.begin(),
    [](unsigned char c){ return tolower(c); });
}

pair<string,string> extractPairs(const vector<string>& full_words){
    unordered_map<pair<string,string>, int, PairHash> contador;
    contador.reserve(full_words.size());
    
    for(int i = 0; i + 1 < full_words.size(); i++){
        if (full_words[i] != "</w>" && full_words[i+1] != "</w>"){
            contador[{full_words[i], full_words[i+1]}]++;
        }
    }
    
    pair<string,string> max_key = {"", ""};
    int max_count = 0;
    for (const auto& [pair, count] : contador){
        if (count > max_count){
            max_count = count;
            max_key = pair;
        }
    }
    return max_key;
}


void applyMergeRule(vector<string> &full_words, pair<string,string> rule){
    bool cond = true;
    int ind = 0;
    while(cond){
        if(full_words[ind] == rule.first && full_words[ind+1] == rule.second){
            full_words[ind] = rule.first+rule.second;
            full_words.erase(full_words.begin() + ind + 1);
        }
        if (ind == full_words.size()){
            cond = false;
        }  
        ind++;
    }
}


vector<string> breakWordSentence(string sentence){
    vector<string> output;
    vector<string> wordList = breakSentence(sentence);
    int nwords = wordList.size();
    for (int i = 0; i< nwords; i++){
        int lenword = wordList[i].size();
        for(int j = 0; j< lenword; j++){
            char single = wordList[i][j];
            string toAdd(1,single);
            output.push_back(toAdd);
        }
        output.push_back("</w>");
    }
    return output;
}


void trainBPE(string input, int size, vector<string> &vocab, vector<string> &merges){
    normalize(input);
    cout << "Text normalized" << "\n";
    vector<string> full_words = breakWordSentence(input);
    addInitialVocab(full_words, vocab);
    int tamanio = full_words.size();
    int fvocab = vocab.size();
    int k = 0;
    cout << "Generating vocab" << "\n";
    for(int j=0; j < size - fvocab - 6; j++){
        if (j % 100 ==0){
            cout << "step :" << j << " / " << size - fvocab - 6 << "\n";
        }
        pair<string,string> merge_pair = extractPairs(full_words);
        if (merge_pair.first != "" && merge_pair.second != ""){
            vocab.push_back(merge_pair.first+merge_pair.second);
            merges.push_back(merge_pair.first+" "+merge_pair.second);
            applyMergeRule(full_words, merge_pair);
        }
        else{
            break;
        }
    }
}


int main(){
    int size_vocab = 12000;
    std::ifstream file("/your/corpus/file.txt");
    std::string content((std::istreambuf_iterator<char>(file)),
                     std::istreambuf_iterator<char>());
    string corpus = content.substr(0,100000);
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