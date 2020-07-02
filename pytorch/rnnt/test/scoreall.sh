#!/bin/bash

# Hub5.2000
for d in ctm/Hub5.2000/* 
do
    /u/cuix/testi/873/scoring/score.hub5.py  $d
done

# Hub5.2000.ch
for d in ctm/Hub5.2000.ch/* 
do
    /u/cuix/testi/873/scoring/score.hub5ch.py $d
done

