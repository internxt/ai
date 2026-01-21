#include "utils.hpp"

#ifndef TRAINER_H
#define TRAINER_H

pair<string,string> extractPairs(const vector<string>& full_words);

void trainBPE(string input, int size, vector<string> &vocab, vector<string> &merges);

#endif
