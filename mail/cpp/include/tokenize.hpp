#include "utils.hpp"

#ifndef TOKENIZE_H
#define TOKENIZE_H

using namespace std;


// Removes </w> character from the list of words
void removeW(vector<string> &text);


// Given a vector of tokens, they are transformed to their integer equivalent, a mask is produced from here
void assignTokens(vector<int> &output,  vector<float> &mask, map<string,int> vocabulary, vector<string> words);


// Tokenizes a text given a vocabulary and merge rules
void bpeTokenizer(vector<int> &output, vector<float> &mask, string text, string vocabPath, string mergesPath, int finalSize);

#endif
