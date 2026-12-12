#!/bin/tcsh -f
# generate.csh -- make a v4 protein-altloc training-data set ("boiled" 1aho recipe).
#
# Usage:    generate.csh <outdir> [nsamples]
#
# Defaults: 1000 samples, fixed protein (--seed 6000) from 1aho/gt48.pdb
#           20 altlocs, 76 waters, 20 altloc swaps/res, shift-scale 1.0
#           5000 flood waters, --vary-flood, per-conf phenix.geommin, fast refmac
#
# With Slurm (sbatch on PATH) this submits an array job: the partition is
# COWCAT_PARTITION_REFMAC (else COWCAT_PARTITION_CPU, else the cluster default)
# and the account/QOS come from settings.local, see settings.template.
# Without Slurm the samples are generated here, as many at once as the cores
# allow.
#
# Edit the parameters below if you want a different recipe.

if ($#argv < 1) then
    echo "Usage: $0 <outdir> [nsamples]"
    exit 1
endif

set outdir   = $1
set nsamples = 1000
if ($#argv >= 2) set nsamples = $2

set here = `dirname $0`
set site_args = ()
set partition = `sh $here/cowcat_site.sh get COWCAT_PARTITION_REFMAC`
if ( "$partition" != "" ) set site_args = ( --partition $partition )

ccp4-python $here/generate_protein.py --submit --nsamples $nsamples \
            --outdir $outdir --seed 6000 \
            --reference-pdb 1aho/gt48.pdb \
            --n-altlocs 20 \
            --nwaters 76 \
            --shift-scale 1.0 \
            --altloc-swaps-per-res 20 \
            --per-conf-geommin \
            --n-flood 5000 --flood-occ 0.03 \
            $site_args \
            --max-array 300 \
            --fast-refmac --vary-flood
