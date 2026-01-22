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

#ifndef UTILS_H
#define UTILS_H

using namespace std;

inline const vector<string> PUNCTUATIONR = {"-","^",">","<"};
inline const vector<string> PUNCTUATION = {"!",",",".","?","¿","¡",";","/","%",":","[","]","(",")","_","\\","=","+","*","&","·","@","$","#","~"};

struct PairHash {
    size_t operator()(const pair<string,string>& p) const {
        return hash<string>{}(p.first) ^ (hash<string>{}(p.second) << 1);
    }
};


void removeNonPrintable(string& input);


void jsonexport(string out_file,  vector<pair<string,int>> vocabulary);


void txtexport(string out_file, vector<string> merges);


vector<string> breakSentence(string sentence);


vector<string> breakWordSentence(string sentence);


void addInitialVocab(vector<string> chars, vector<string> &vocab);


void replaceAB(string &text, const string& A, const string& B);


void findMergeAB(vector<string> &wordVector, string A, string B );


vector<int> assignTokens(vector<vector<string>> brokenWords, map<string,int> vocabulary);


void normalize(string &text);


void applyMergeRule(vector<string> &full_words, pair<string,string> rule);

#endif
