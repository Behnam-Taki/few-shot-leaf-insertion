"""Constants of the exploratory study. Fixed before any of its scores on arXiv or NHTSA."""
MULT=(.125,.25,.5,1.,2.,4.)                 # multiples of the moment estimate of omega, for ranking and for routing
RANK_ONLY_LIMIT=True                        # also the limit of an infinitely strong prior (ranking only)
CONTROL_DRAWS=5                             # wrong parents and random groups per split
TEEN_T,TEEN_W=16.,(.1,.3,.5,.7,.9); TEEN_PUBLISHED=.5
LOGIT=16.
SEEDS=(0,1,2)
# Steps and learning rates of the two trained generators: best mean calibrated score on held-out base leaves of the old O*NET and CFPB
# development data (MiniLM, split 0; 10 settings of DFSL, 6 of CEC). No new leaf was scored for this choice. Architectures follow the official code.
DFSL=dict(way=5,q_novel=15,q_base=15,episodes=8,scale=10.,pre_steps=300,pre_lr=.01,steps=200,lr=.003,momentum=.9,decay=5e-4)
CEC=dict(way=15,low=15,q=5,steps=200,lr=.02,momentum=.9,decay=5e-4,dropout=.5,temperature=16.)
CONTROL_SEED=27122026
SPLIT_WINS=4
