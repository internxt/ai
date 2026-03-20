#include "tokenize.hpp"

using namespace std;


void removeW(vector<string> &text){
    auto it = find(text.begin(), text.end(), "</w>");
    while( it != text.end()){
        text.erase(it);
        it = find(it, text.end(), "</w>");
    }
}


void assignTokens(vector<int> &output,  vector<float> &mask, map<string,int> vocabulary, vector<string> words, int finalSize){
    output.push_back(vocabulary["<s>"]);
    mask.push_back(0.0);
    int numWords = words.size();
    for(int i=0; i<numWords; i++){
        if(vocabulary.count(words[i])){
            output.push_back(vocabulary[words[i]]);
        }
        else{
            output.push_back(vocabulary["<unk>"]);
        }
        mask.push_back(0.0);
    }
    output.push_back(vocabulary["</s>"]);
    mask.push_back(0.0);

    if(finalSize > output.size()){
        int recorrido =  finalSize-output.size();
        for(int i=0; i<recorrido; i++){
            output.push_back(vocabulary["<pad>"]);
            mask.push_back(-1e6);
        }
    }

    if(finalSize < output.size()){
        output.resize(finalSize);
        mask.resize(finalSize);
    }
}


void bpeTokenizer(vector<int> &output, vector<float> &mask, string text, string vocabPath, string mergesPath, int finalSize){
    map<string,int> vocabulary = vocabRead(vocabPath);
    vector<pair<string,string>> merges = mergesRead(mergesPath);
    int nrules = merges.size();
    normalize(text);
    vector<string> words = breakWordSentence(text);
    int nwords = words.size();
    for(int i=0;i<nrules;i++){
        pair<string,string> rule = merges[i];
        applyMergeRule(words, rule);
    }
    removeW(words);
    assignTokens(output, mask, vocabulary, words, finalSize);
}