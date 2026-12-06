import numpy as np
import h5py

# descargar antes:
# wget http://ann-benchmarks.com/fashion-mnist-784-euclidean.hdf5

f=h5py.File("fashion-mnist-784-euclidean.hdf5","r")
X=np.array(f["train"]).astype("float32")
f.close()

print("fashion-mnist:",X.shape)

g=open("fashion.fvecs","wb")
for v in X:
    g.write(np.int32(X.shape[1]).tobytes())
    g.write(v.tobytes())
g.close()
print("escrito fashion.fvecs")
