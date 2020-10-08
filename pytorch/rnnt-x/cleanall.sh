#!/bin/sh
rm -r init0 __pycache__
rm -r sdir ldir
spj train.pj delete all
sleep 10
spj train.pj start
 

