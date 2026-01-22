#include "utils.hpp"
using namespace std;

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


void jsonexport(string out_file,  vector<pair<string,int>> vocabulary){
    ofstream file(out_file);
    file << "{\n";
    bool first = true;
    int size = vocabulary.size();
    for (int i = 0; i<size ; i++){
        file << "   \"" << vocabulary[i].first<< "\" :" << vocabulary[i].second;
        if(i+1 != size){
            file << ",";
            file << "\n";
        } 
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

