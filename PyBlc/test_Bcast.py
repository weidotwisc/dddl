import pyblc
import numpy as np



pyblc.sncInitMPI("dummy")

print("--- Rank "+str(pyblc.sncQRank()))

F = np.array(np.random.rand(3),np.float32)

print("--- Rank "+str(pyblc.sncQRank())+" "+str(F))

length = F.size
handle = pyblc.sncPrepareCPUBuffer(length)

pyblc.sncWriteNPArrayToBuffer(F,handle,0,F.size)

pyblc.sncBroadcast(handle,length)

pyblc.sncReadNPArrayFromBuffer(F,handle,0,F.size)

print("--- Rank "+str(pyblc.sncQRank())+" "+str(F))

