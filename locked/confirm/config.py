"""Every constant of the confirmatory test. Locked by LOCK.sha256 before any score on the new corpora."""
ORDER=['arxiv','nhtsa']; RESERVE='hupd'      # the reserve is used only if one of the two fails the admission rule
ENCODERS={
 'minilm':('sentence-transformers/all-MiniLM-L12-v2','a50ef00143b4d5391434df20ae11632588ac25be','d2d541e5f101695ae495eacd867a8d025ecfe8f9674fb23aa6cf93cdb60a5542','mean'),
 'bge':('BAAI/bge-base-en-v1.5','a5beb1e3e68b9ab74eb54cfd186867f64f240e1a','c7c1988aae201f80cf91a5dbbd5866409503b89dcaba877ca6dba7dd0a5167d7','cls')}
MAXLEN=128
SALT='HTC-final-v1'; MIN_DOCS,MAX_DOCS,MIN_WORDS=20,50,10
MIN_RECEIVING,MIN_NEW=8,30                  # v1.1: 40 -> 30 after counting leaves and before any score (see PROTOCOL_FA.md)
SPLITS=[0,1,2,3,4]; SPLIT_BASE=26122026
HOSTS=['local','global']; HOST_STEPS=400
SPEC=dict(q=5,cq=3,sup=15,folds=3)            # queries, calibration queries, support pool of a new leaf, calibration folds
SHOTS={1:7,5:3}                                # shots: number of disjoint support draws
COARSE_MULT=(1.,.5,2.,.25,4.,.125); COARSE_BIAS=(0.,-2.,2.,-4.,4.,-6.,6.,-8.,-10.,-12.)
SPLIT_WINS=4
