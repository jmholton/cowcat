#!/bin/tcsh -f
# pack.csh -- pack sample_NNNNN dirs into X/Y/S npy arrays for training.
#
# Usage:    pack.csh <data_dir> [encoding]
#
# encoding (default: ssqrt):
#   ssqrt     -- signed-sqrt cross-Patterson  -> <data_dir>_ssqrt/
#   unitratio -- unit-ratio deconvolution     -> <data_dir>_unitratio/
#   raw       -- raw cross-Patterson          -> <data_dir>_rawcrossp/

if ($#argv < 1) then
    echo "Usage: $0 <data_dir> [ssqrt|unitratio|raw]"
    exit 1
endif

set data     = $1
set encoding = ssqrt
if ($#argv >= 2) set encoding = $2

set name = `basename $data`

set extra_flags = ""
if ( "$encoding" == "unitratio" ) then
    set outdir = ${data}_unitratio
    set extra_flags = "--crossp-unitratio"
else if ( "$encoding" == "raw" ) then
    set outdir = ${data}_rawcrossp
    set extra_flags = "--crossp-raw"
else
    set outdir = ${data}_ssqrt
endif

mkdir -p $outdir
# Slurm if present (CPU partition and COWCAT_EXCLUDE from settings.local, see
# settings.template), otherwise run here in the foreground.
set here = `dirname $0`
set python = `sh $here/cowcat_site.sh python`
sh $here/cowcat_site.sh run cpu --cpus 8 \
    --name pack_$name --output $outdir/pack_%j.log -- \
    $python pack.py --data $data --outdir $outdir $extra_flags --workers 8 --force

