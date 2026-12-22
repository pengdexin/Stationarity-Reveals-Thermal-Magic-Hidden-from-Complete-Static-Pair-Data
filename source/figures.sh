#!/bin/bash
set -eu
# Input: check_v3.py CSV. Plot coordinates use T-1.1 for the TikZ origin.
export LC_ALL=C
awk -F, 'NR>1 {printf "%.9f %.10f\n",$1-1.1,$4}' square.csv >pair.dat
awk -F, 'NR>1 {printf "%.9f %.10f\n",$1-1.1,$5}' square.csv >triple.dat
awk -F, 'NR>1 && $1>=1.90 {printf "%.9f %.10f\n",$1-1.9,1000*$12}' square.csv >cost.dat
awk -F, 'NR>1 && $1>=1.90 {printf "%.9f %.10f\n",$1-1.9,100*(1-(1+$3)/sqrt(2))/2}' square.csv >input.dat
