#include "trainer.hpp"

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

void trainBPE(string input, int size, vector<string> &vocab, vector<string> &merges){
    normalize(input);
    cout << "Text normalized" << "\n";
    vector<string> full_words = breakWordSentence(input);
    addInitialVocab(full_words, vocab);
    int tamanio = full_words.size();
    int fvocab = vocab.size();
    int k = 0;
    cout << "Generating vocab" << "\n";
    for(int j=0; j < size - fvocab - 5; j++){
        if (j % 10 ==0){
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
