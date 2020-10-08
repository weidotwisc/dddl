#!/bin/sh


breakpoint=8
lr=15.0
modelfile="./param/$lr/$breakpoint.rnn"
next=false

spj train.1.pj start

while ( ! $next )
do
    sleep 10m
    if test -f "$modelfile"; 
    then
        echo "$modelfile exists."
        next=true
    fi
done


spj train.1.pj delete all 

mv ldir ldir.1
./cleanup.sh

spj train.2.pj start



