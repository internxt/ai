#include <iostream>
#include <algorithm>
#include <sstream>
#include <vector>
#include <string>
#include <cctype>
#include <map>
#include <emscripten/emscripten.h>
#include "trainer.h"
using namespace std;
#ifdef __cplusplus

extern "C" {
#endif



 EMSCRIPTEN_KEEPALIVE void bpeTokenizer(int* output, char* textPtr, char** vocabStrPtr, char** rulesJsonPtr, int nrules, int nvocab, int finalsize){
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

    tokenize(text);
    vector<vector<string>> words = breakWordSentence(text);
    int nwords = words.size();
    for(int i=0;i<nrules;i++){
        string rule(rulesJsonPtr[i]);
        vector<string> particles = breakSentence(rule);
        string particleA = particles[0];
        string particleB = particles[1];
        for(int j=0;j<nwords;j++){
            vector<string> &brokenWord = words[j];
            findMergeAB(brokenWord,particleA,particleB);
        }
    }
    int numWords = words.size();
    int k= 0;
    for(int i=0; i<numWords; i++){
        int numTokensi = words[i].size();
        for(int j=0;j<numTokensi;j++){
            string searchToken = words[i][j];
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

#ifdef __cplusplus
}
#endif

// emcc -O3  tokenizer.cpp -o tokenizer.js -s WASM=1  -s MODULARIZE=1  -s ALLOW_MEMORY_GROWTH=1 -s ASSERTIONS=1 -s ENVIRONMENT=web -s EXPORTED_FUNCTIONS='["_bpeTokenizer", "_malloc", "_free"]' -s EXPORTED_RUNTIME_METHODS='["ccall", "cwrap", "getValue", "setValue", "HEAPU8"]' 

// emcc -O3 tokenizer.cpp -o tokenizer.js -s WASM=1 -s MODULARIZE=1 -s ENVIRONMENT=web -s ALLOW_MEMORY_GROWTH=1 -s ASSERTIONS=1 -s EXPORTED_FUNCTIONS='["_bpeTokenizer", "_malloc", "_free"]' -s EXPORTED_RUNTIME_METHODS='["ccall", "cwrap", "getValue", "setValue", "UTF8ToString", "stringToUTF8", "lengthBytesUTF8"]'