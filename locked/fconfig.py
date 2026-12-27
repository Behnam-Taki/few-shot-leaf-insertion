"""Constants of the last planned run. Fixed before any score of this run."""
NEW=['osha','cap']; RESERVE='hupd'                  # stage B; the reserve is used only only after failure of the numerical admission rule. Download failure stops preparation
SHOTS={'A':{1:7,5:3},'B':{1:7,5:3,10:1}}             # number of support draws per shot count
ROUTE=(0.,.1,.25,.5,1.)                              # multiples of omega in the routing scores; ranking stays at omega
MATCH=(.125,.25,.5,1.,2.,4.)                         # scales of the full-prior rows at the base-to-new rate of the prototypes
SHUFFLES=5; SHUFFLE_SEED=27122026                    # fixed-point-free exchanges of the receiving parents' directions
BOOT=2000; BOOT_SEED=26122026
SPLIT_WINS=4; USEFUL=.25                             # points of new-leaf macro-F1; described, not part of the decision
