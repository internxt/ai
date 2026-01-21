#include "tokenize.hpp"

using namespace std;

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
                int toAdd = vocabulary["[UNK]"];
                numericTokens.push_back(toAdd);
            }
        }
    }
    return numericTokens;
}

void bpeTokenizer(int* output, char* textPtr, char** vocabStrPtr, char** rulesJsonPtr, int nrules, int nvocab, int finalsize){
    string text(textPtr);
    vector<string> rulesJson;
    for(int i=0;i<nrules;i++){ 
        string rulei(rulesJsonPtr[i]);
        rulesJson.push_back(rulei);
    }

    vector<string>vocabStr;
    for(int i=0;i<nvocab;i++){ 
        string vocai(vocabStrPtr[i]);
        vocabStr.push_back(vocai);
    }

    normalize(text);
    vector<string> words = breakWordSentence(text);
    int nwords = words.size();
    for(int i=0;i<nrules;i++){
        string rule(rulesJsonPtr[i]);
        vector<string> particles = breakSentence(rule);
        pair<string,string> prule = {particles[0],particles[1]};
        applyMergeRule(words, prule);
    }
    int numWords = words.size();
    int k= 0;
    for(int i=0; i<numWords; i++){
        string searchToken = words[i];
        auto it = find(vocabStr.begin(), vocabStr.end(), searchToken);
        if (it != vocabStr.end()){
            int index = distance(vocabStr.begin(),it);
            output[k] = index;
        }
        else{
            output[k] = nvocab-1;
        }
        k++;
        if (k == finalsize){  
            break;
        }
        
        if (k == finalsize){  
            break;
        }
    }
    try{    
        if(k<finalsize){
            auto it = find(vocabStr.begin(), vocabStr.end(), "</w>");
            int index = distance(vocabStr.begin(),it);
            int miss = finalsize-k;
            for(int j=k;j<k+miss;j++){
                output[j] = index;
            }
        }
    }
    catch(...){
        NULL;
    }

}