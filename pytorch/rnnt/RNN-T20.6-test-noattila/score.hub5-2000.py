#!/usr/bin/python

"""usage: score.py <ctmDir>

Merges all the CTM files in <ctmDir>, writing the results into
<ctmDir>/all.ctm, then scores the result.  This script expects that
<ctmDir> will include the name of the test set [rt03, rt04, or
dev04f].  Scoring results are in <ctmDir>/all.ctm.filt.*
"""

import os, sys, glob, re

ctmDir = sys.argv[1]
ctmRef = ''
werDir = ctmDir + '/wer.hub5-2000/'

os.system('rm -rf ' + werDir)
os.makedirs(werDir)

if len(sys.argv) > 2 :
    ctmRef = sys.argv[2] + '/'

silD = frozenset(['~SIL', '<s>', '</s>', '[cough]', '[laughter]',
                  '[lipsmack]', '[mn]', '[noise]', '[pause]',
                  '[sigh]', '~VN', '~NS'])

pauseD = frozenset(['%HESITATION','UH','UM','EH','MM','HM','AH','HUH','HUM','HA','ER','OOF','HEE','ACH','EEE','EW'])

# merge the ctm files in the directory
uttA = {}
outN = werDir+'/all.ctm'
outF = file(outN, 'w')
outL = []
fmt = '%s %s %8.3f %8.3f %20s 0.8 %8s %s\n'
ctmL = glob.glob(ctmDir+'/*.ctm')
for ctmN in ctmL:
    if ctmN == ctmDir+'/all.ctm': continue
    ctmF = file(ctmN, 'r')
    for line in ctmF:
        if line.startswith(';;'): continue
        f = line.split()
        token = re.sub('\(\d+\)$','',f[4])
        if token in silD:
            ttyp = 'non-lex'
        elif token in pauseD:
            ttyp = 'fp'
        else:
            ttyp = 'lex'
        spkE = f[0].find('#')
        spk = f[0][spkE-1:spkE]
        if spk.endswith('A'):
            ch = '1'
        else:
            ch = '2'
        if ttyp == 'non-lex':
            spk = 'null'
        token_fields = token.split('_')
        number_of_fields = len(token_fields)
        if number_of_fields > 1:
            term_duration = float(f[3])
            splitted_duration = 1.0*term_duration/number_of_fields
            cur_start_time = float(f[2])
            for i in range(number_of_fields):
                outL.append(fmt % (f[1], ch, cur_start_time, splitted_duration, token_fields[i], ttyp, spk))
                cur_start_time += splitted_duration
        else:
            outL.append(fmt % (f[1], ch, float(f[2]), float(f[3]), token, ttyp, spk))
        uttA[f[0]] = 1
    ctmF.close()

# merge the ctm files in the directory
ctmL = glob.glob(ctmRef+'/*.ctm')
for ctmN in ctmL:
    if ctmN == ctmDir+'/all.ctm':
        continue
    ctmF = file(ctmN, 'r')
    for line in ctmF:
        if line.startswith(';;'):
            continue
        f = line.split()
        if f[0] in uttA:
            continue
        token = re.sub('\(\d+\)$','',f[4])
        if token in silD:
            ttyp = 'non-lex'
        elif token in pauseD:
            ttyp = 'fp'
        else:
            ttyp = 'lex'
        spkE = f[0].find('#')
        spk = f[0][spkE-1:spkE]
        if spk.endswith('A'):
            ch = '1'
        else:
            ch = '2'
        if ttyp == 'non-lex':
            spk = 'null'
        token_fields = token.split('_')
        number_of_fields = len(token_fields)
        if number_of_fields > 1:
            term_duration = float(f[3])
            splitted_duration = 1.0*term_duration/number_of_fields
            cur_start_time = float(f[2])
            for i in range(number_of_fields):
                outL.append(fmt % (f[1], ch, cur_start_time, splitted_duration, token_fields[i], ttyp, spk))
                cur_start_time += splitted_duration
        else:
            outL.append(fmt % (f[1], ch, float(f[2]), float(f[3]), token, ttyp, spk))
    ctmF.close()


outL.sort()
for out in outL: outF.write(out)
outF.close()

# now run the scoring
sctkPath = '/speech6/babel0_nb_HLT/NIST_software/sctk-2.4.10/bin'
# sctkPath = '/speech7/saon1/torch/BN50/scoring'
glm = '/speech7/saon1/torch/SWB/scoring/en20030414.glm'
ref = '/speech6/bedk5_HLT/testi/879/refs/eval2000-swb.stm'

cmd = 'pushd %s; ' \
      'rm -f *.filt; ' \
      'export PATH=%s:$PATH; ' \
      'hubscr.pl -V -h rt-stt -l english -g %s -r %s all.ctm; ' \
      'head -24 *.dtl; ' \
      'popd' % (werDir, sctkPath, glm, ref)
os.system(cmd)
