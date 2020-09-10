
#include <Python.h>

#include <numpy/arrayobject.h>
//#include "blc_loader_interf.h"
#include "blc_sync_interf.h"
#include "dlcommC.h"
////////////////////////////////////////////////////////////////////////////////
//static PyObject *
//pyblc_ldrinit(PyObject *self, PyObject *args) {
//  const char *fname;
//  unsigned long cap,augmode,width,height,lblsz,bsz,Nthr,rank,Nranks;
//
//  if (!PyArg_ParseTuple(args, "kskkkkkkkk", &cap,&fname, &augmode,&width,&height,&lblsz,
//			&Nthr, &bsz, &rank, &Nranks))
//    return NULL;
//
//  uint64_t rv = blcldr_Init(cap,fname,augmode,width,height,
//			     lblsz,Nthr,bsz,rank,Nranks);
//  return Py_BuildValue("k", rv);
//}



////////////////////////////////////////////////////////////////////////////////
//static PyObject *
//pyblc_ldrinitWithBufs(PyObject *self, PyObject *args) {
//  const char *fname;
//  PyArrayObject *ivec,*lvec;
//  unsigned long cap,augmode,width,height,lblsz,bsz,Nthr,rank,Nranks;
//
//  if (!PyArg_ParseTuple(args, "O!O!kskkkkkkkk", &PyArray_Type,  &ivec,
//			&PyArray_Type,  &lvec,
//			&cap,&fname, &augmode,&width,&height,&lblsz,
//			&Nthr, &bsz, &rank, &Nranks))
//    return NULL;
//  if (NULL == ivec || NULL==lvec)  {
//    fprintf(stderr,"PYBLC_ERROR ldrInitWithBufs buffer vector was zero");
//    return NULL;
//  }
//  if (ivec->descr->type_num != NPY_UINT64 || lvec->descr->type_num != NPY_UINT64) {
//    fprintf(stderr, "PYBLC ERROR ldinitwithbufs descr type check failed \n");
//    return NULL;                           /* needs to be float */
//  }
//  uint64_t* civec,*clvec;
//  civec = (uint64_t*)ivec->data;
//  clvec = (uint64_t*)lvec->data;
//
//  uint64_t rv = blcldr_InitWithBufs(civec,clvec,cap,fname,augmode,width,height,
//			     lblsz,Nthr,bsz,rank,Nranks);
//  return Py_BuildValue("k", rv);
//}


////////////////////////////////////////////////////////////////////////////////
//
////////////////////////////////////////////////////////////////////////////////
//static PyObject *
//pyblc_ldrnextbatch(PyObject *self, PyObject *args) {
//  uint64_t hdl;
//  if (!PyArg_ParseTuple(args, "k",  &hdl))
//    return NULL;
//
//  blcldr_batch *ptr= blcldr_NextBatch(hdl);                                   // hdl identifies loader instance
//
//  uint32_t *pL = blcldr_AccessLabels(ptr);
//  float *pI = blcldr_AccessImgs(ptr);
//
//  npy_intp idims[4]={ptr->bsz,ptr->hght,ptr->wdth,ptr->chnls};
//  npy_intp ldims[2]={ptr->bsz,ptr->lblsz};
//  PyArrayObject *pImgs = (PyArrayObject*)(PyArray_SimpleNewFromData(4, idims, NPY_FLOAT, (void*)(pI)));
//  PyArrayObject *pLbls = (PyArrayObject*)(PyArray_SimpleNewFromData(2,ldims,NPY_FLOAT,(void*)(pL)));
//
//  return Py_BuildValue("OO",pLbls,pImgs);
//  //  return PyArray_Return(pImgs);
//}
//
//////////////////////////////////////////////////////////////////////////////////
//static PyObject *
//pyblc_ldrnextbatchWithBufs(PyObject *self, PyObject *args) {
//  uint64_t hdl;
//  if (!PyArg_ParseTuple(args, "k",  &hdl))
//    return NULL;
//
//  uint32_t index = blcldr_NextBatchWithBufs(hdl);                               // hdl identifies loader instance
//
//  return Py_BuildValue("k",index);
//  //  return PyArray_Return(pImgs);
//}
//
//static PyObject *
//pyblc_ldrfinalize(PyObject *self, PyObject *args) {
//  uint64_t rv;
//  if (!PyArg_ParseTuple(args, "k",  &rv))
//    return NULL;
//  blcldr_Finalize(rv);
//  return Py_BuildValue("k", 1);
//}
  


/*******************************************************************************
 * query num of ranks
 *******************************************************************************/
static PyObject*
pyblc_sncQNranks(PyObject *self, PyObject *args) {
  long R = blcsnc_QNranks();
  return Py_BuildValue("l", R);
}

/*******************************************************************************
 * query the rank
 *******************************************************************************/
static PyObject*
pyblc_sncQRank(PyObject *self, PyObject *args) {
  long R = blcsnc_QRank();
  return Py_BuildValue("l", R);
}


/*******************************************************************************
 * Initialize distributed environment, arg is number of gpus in a node
 *******************************************************************************/
static PyObject*
pyblc_sncInitMPI(PyObject *self, PyObject *args) {
  char *mode;
  if (!PyArg_ParseTuple(args, "s",&mode))
    return NULL;
  blcsnc_Init(mode);
  return Py_BuildValue("l", 1);
}


/*******************************************************************************
 * Finalize distributed environment, relies on MPI stopping on error, 
 * i.e. MPI default behavior
 *******************************************************************************/
static PyObject*
pyblc_sncFinalizeMPI(PyObject *self, PyObject *args) {
  blcsnc_Finalize();
  return Py_BuildValue("l", 1);
}

/*******************************************************************************
 *******************************************************************************/
static PyObject*
pyblc_sncBarrier(PyObject *self, PyObject *args) {
  blcsnc_Barrier();
  return Py_BuildValue("l", 1);
}



/*******************************************************************************
 * Takes in the size and makes a cpu buffer for it, argument is a long with 
 * the length (in bytes)
 * returns an unsigned long number as a 'handle' to the buffer 
 *******************************************************************************/
static PyObject*
pyblc_sncPrepareCPUBuffer(PyObject *self, PyObject *args) {
  long sz;
  if (!PyArg_ParseTuple(args, "l",&sz))
    return NULL;
 
  unsigned long r = (unsigned long)malloc(sz);
  return Py_BuildValue("k", r);
}


/*******************************************************************************
 * Writes numpy array at position into buffer, arguments are a numpy float array
 * the 'handle' for the buffer, an offset and length (in number of floats)
 * O! causes the parse to fail if the incoming object is not an array via 
 * the specfified 'PyArray_Type'. Note that despite an address is passed in 
 * apparently no value is stored there, it is just read to check the type
 *******************************************************************************/
static PyObject*
pyblc_sncWriteNPArrayToBuffer(PyObject *self, PyObject *args) {
  long offset,length;
  unsigned long ptr;
  PyArrayObject *vec;
  float *cvec;

  if (!PyArg_ParseTuple(args, "O!kll",&PyArray_Type,  &vec,&ptr,&offset,&length))
    return NULL;
  if (NULL == vec)  return NULL;
  /* fprintf(stderr, "WriteToBuffer Checked vec, descr=%p \n",vec->descr);*/
  if (vec->descr->type_num != NPY_FLOAT) {
    fprintf(stderr, "WriteToBuffer descr type check failed \n");
    return NULL;                           /* needs to be float */
  }
  /* fprintf(stderr, "WriteToBuffer Checked descriptor type \n"); */

  cvec = (float*)vec->data;                                                     /* input data */
  float *tgt = (float *)ptr;
  memcpy(tgt+offset,cvec,length*sizeof(float));

  return Py_BuildValue("l", 1);
}


/*******************************************************************************
 * Reads numpy array from position in buffer. Arguments are a numpy array,
 * handle of the buffer and offset and length (in number of bytes)
 *******************************************************************************/
static PyObject*
pyblc_sncReadNPArrayFromBuffer(PyObject *self, PyObject *args) {
  long offset,length;
  unsigned long ptr;
  PyArrayObject *vec;
  float *cvec;

  if (!PyArg_ParseTuple(args, "O!kll",&PyArray_Type,  &vec,&ptr,&offset,&length))
    return NULL;
  if (NULL == vec)  return NULL;
  /*  fprintf(stderr, "ReadFromBuffer Checked vec, descr=%p \n",vec->descr);*/
  if (vec->descr->type_num != NPY_FLOAT) {
    fprintf(stderr, "ReadFromBuffer descr type check failed \n");
    return NULL;                           /* needs to be float */
  }
  /* fprintf(stderr, "ReadFromBuffer Checked descriptor type \n"); */

  cvec = (float*)vec->data;                                                     /* input data */
  float *tgt = (float *)ptr;
  memcpy(cvec,tgt+offset,length*sizeof(float));

  return Py_BuildValue("l", 1);
}


/*******************************************************************************
 * Takes in the size and makes a pinned buffer for it, argument is a long with 
 * the length (in bytes)
 * returns an unsigned long number as a 'handle' to the buffer 
 *******************************************************************************/
static PyObject*
pyblc_sncPrepareCudaHostBuffer(PyObject *self, PyObject *args) {
  long sz;
  if (!PyArg_ParseTuple(args, "l",&sz))
    return NULL;
 
  unsigned long r = blcsnc_PrepareCudaHostBuf(sz);
  float *pF = (float *)r;
  int k;
  for (k=0;k<sz/4;k++)
    pF[k]=k;
  return Py_BuildValue("k", r);
}

/*******************************************************************************
 * Takes in the size and makes a deivce buffer for it, argument is a long with 
 * the length (in bytes)
 * returns an unsigned long number as a 'handle' to the buffer 
 *******************************************************************************/
static PyObject*
pyblc_sncPrepareCudaDevBuffer(PyObject *self, PyObject *args) {
  long sz;
  if (!PyArg_ParseTuple(args, "l",&sz))
    return NULL;
 
  unsigned long r = blcsnc_PrepareCudaDevBuf(sz);
  return Py_BuildValue("k", r);
}

/*******************************************************************************
 * Takes a list of size, address, size, address, ... int64 numbers for buffers
 * on GPU and submits a reduction of all the floating point numbers. 
 * the input comes as a numpy array of 64bit ints.
 * returns a resource handle that is used to retrieve the result.
 * The background computation uses the supplied buffer to assemble the 
 * fractured weights into one large array
 *******************************************************************************/
static PyObject *
pyblc_sncSubmitallreducemulti(PyObject *self, PyObject *args) {
  PyArrayObject *vec;
  uint64_t *cvec;
  unsigned long bhdl;
  float scl_factor;

  if (!PyArg_ParseTuple(args, "O!lf",&PyArray_Type,  &vec, &bhdl, &scl_factor))
    return NULL;
  if (NULL == vec)  return NULL;
  if (vec->descr->type_num != NPY_UINT64) {
    fprintf(stderr, "allreducemulti descr type check failed \n");
    return NULL;                           /* needs to be float */
  }
  if (vec->nd!=1) {
    fprintf(stderr, "allreducemulti array not dimension 1\n");
    return NULL;
  }
  long L = vec->dimensions[0];
  cvec = (uint64_t *)vec->data;
  //  fprintf(stderr, "Received vector for allreducemulti\n");
									
  float *pBuf = (float *)bhdl;                                         /* get provided buffer */
  long j,numW=0;
  for (j=0;j<L;j+=2) 
    numW += cvec[j];                                                   /* compute number of floats to reduce */
  numW /= sizeof(float);                                           
  blcsnc_FloatGatherGPUTensors(pBuf,cvec,L);                           /* collect into cudahost buffer */
  uint64_t handle = blcsnc_SubmitFloatAllreduce(pBuf,numW);
  return Py_BuildValue("k", handle);
}




/*******************************************************************************
 * Waits for the background computation to complete, so that all results are in
 * in the buffer used for submission.
 *******************************************************************************/
static PyObject *
pyblc_sncWaitallreducemulti(PyObject *self, PyObject *args) {
  uint64_t rsrchdl;
  if (!PyArg_ParseTuple(args, "k", &rsrchdl))
    return NULL;
  blcsnc_RetrieveFloatAllreduce(rsrchdl);

  return Py_BuildValue("l", 1);
}


/*******************************************************************************
 * Takes a list of size, address, size, address, ... int64 numbers for buffers
 * on GPU and copies the results from the supplied buffer into the fractured
 * GPU locations supplied by the list.
 *******************************************************************************/
static PyObject *
pyblc_sncRetrieveallreducemulti(PyObject *self, PyObject *args) {
  PyArrayObject *vec;
  uint64_t *cvec;
  unsigned long bhdl;
  float scl_factor;

  if (!PyArg_ParseTuple(args, "O!lf",&PyArray_Type,  &vec, &bhdl, &scl_factor))
    return NULL;
  if (NULL == vec)  return NULL;
  if (vec->descr->type_num != NPY_UINT64) {
    fprintf(stderr, "allreducemulti descr type check failed \n");
    return NULL;                           /* needs to be float */
  }
  if (vec->nd!=1) {
    fprintf(stderr, "allreducemulti array not dimension 1\n");
    return NULL;
  }
  long L = vec->dimensions[0];
  cvec = (uint64_t *)vec->data;
  //  fprintf(stderr, "Received vector for allreducemulti\n");
									
  float *pBuf = (float *)bhdl;                                         /* get provided buffer */
  long j,numW=0;
  for (j=0;j<L;j+=2) 
    numW += cvec[j];                                                     /* compute number of floats to reduce */
  numW /= sizeof(float);                                           
  blcsnc_DeviceSync();
  blcsnc_FloatDistribGPUTensors(pBuf,cvec,L,scl_factor);
  return Py_BuildValue("l", 1);
}



static PyObject *
pyblc_sncAccessFloatBuffer(PyObject *self, PyObject *args) { 
  unsigned long bhdl,index;
  if (!PyArg_ParseTuple(args, "ll",&bhdl,&index))
    return NULL;
  float *pBuf = (float *)bhdl;     
  float res = pBuf[index];
  return Py_BuildValue("f", res);
}

/*******************************************************************************
 * Takes a list of size,address tuples of GPU buffers and gathers them into 
 * the provided single buffer, which may reside on host (pinned) or GPU
 * and is obtained with a 'prepare...' function from the snc component
 *******************************************************************************/
static PyObject *
pyblc_sncGatherFloatBuffers(PyObject *self, PyObject *args) { 
  PyArrayObject *vec;
  uint64_t *cvec;
  unsigned long bhdl;
  
  if (!PyArg_ParseTuple(args, "O!l",&PyArray_Type,  &vec, &bhdl))
    return NULL;
  if (NULL == vec)  return NULL;
  if (vec->descr->type_num != NPY_UINT64) {
    fprintf(stderr, "allreducemulti descr type check failed \n");
    return NULL;                           /* needs to be float */
  }
  if (vec->nd!=1) {
    fprintf(stderr, "allreducemulti array not dimension 1\n");
    return NULL;
  }
  long L = vec->dimensions[0];
  cvec = (uint64_t *)vec->data;

  float *pBuf = (float *)bhdl;                                         /* get provided buffer */
  blcsnc_FloatGatherGPUTensors(pBuf,cvec,L);                           /* collect into cudahost buffer */
  return Py_BuildValue("l", 1);
}



/*******************************************************************************
 * Takes a list of size, address, size, address, ... int64 numbers for buffers
 * on GPU and a single buffer and distributes the content of single buffer 
 * over the ones in the map, applying a scale factor.
 *******************************************************************************/
static PyObject *
pyblc_sncDistribFloatBuffers(PyObject *self, PyObject *args) {
  PyArrayObject *vec;
  uint64_t *cvec;
  unsigned long bhdl;
  float scl_factor;

  if (!PyArg_ParseTuple(args, "O!lf",&PyArray_Type,  &vec, &bhdl, &scl_factor))
    return NULL;
  if (NULL == vec)  return NULL;
  if (vec->descr->type_num != NPY_UINT64) {
    fprintf(stderr, "allreducemulti descr type check failed \n");
    return NULL;                           /* needs to be float */
  }
  if (vec->nd!=1) {
    fprintf(stderr, "allreducemulti array not dimension 1\n");
    return NULL;
  }
  long L = vec->dimensions[0];
  cvec = (uint64_t *)vec->data;
  //  fprintf(stderr, "Received vector for allreducemulti\n");
									
  float *pBuf = (float *)bhdl;                                         /* get provided buffer */
  blcsnc_FloatDistribGPUTensors(pBuf,cvec,L,scl_factor);
  return Py_BuildValue("l", 1);
}

/*******************************************************************************
 * Takes a list of size, address, size, address, ... int64 numbers for buffers
 * on GPU and performs a reduction of all the floating point numbers. 
 * the input comes as a numpy array of 64bit ints.
 *******************************************************************************/
static PyObject *
pyblc_sncAllreducemulti(PyObject *self, PyObject *args) {
  PyArrayObject *vec;
  uint64_t *cvec;
  unsigned long bhdl;
  float scl_factor;

  if (!PyArg_ParseTuple(args, "O!lf",&PyArray_Type,  &vec, &bhdl, &scl_factor))
    return NULL;
  if (NULL == vec)  return NULL;
  if (vec->descr->type_num != NPY_UINT64) {
    fprintf(stderr, "allreducemulti descr type check failed \n");
    return NULL;                           /* needs to be float */
  }
  if (vec->nd!=1) {
    fprintf(stderr, "allreducemulti array not dimension 1\n");
    return NULL;
  }
  long L = vec->dimensions[0];
  cvec = (uint64_t *)vec->data;
  //  fprintf(stderr, "Received vector for allreducemulti\n");
									
  float *pBuf = (float *)bhdl;                                         /* get provided buffer */
  long j,numW=0;
  for (j=0;j<L;j+=2) 
    numW += cvec[j];                                                     /* compute number of floats to reduce */
  numW /= sizeof(float);                                           
  blcsnc_FloatGatherGPUTensors(pBuf,cvec,L);                           /* collect into cudahost buffer */
  blcsnc_FloatAllreduce(pBuf,numW);
  blcsnc_FloatDistribGPUTensors(pBuf,cvec,L,scl_factor);
  return Py_BuildValue("l", 1);
}

/*******************************************************************************
 * Takes a list of size, address, size, address, ... int64 numbers for buffers
 * on GPU and performs a reduction of all the floating point numbers. 
 * the input comes as a numpy array of 64bit ints.
 *******************************************************************************/
static PyObject *
pyblc_sncBroadcastmulti(PyObject *self, PyObject *args) {
  PyArrayObject *vec;
  uint64_t *cvec;
  unsigned long bhdl;
  float scl_factor;

  if (!PyArg_ParseTuple(args, "O!lf",&PyArray_Type,  &vec, &bhdl, &scl_factor))
    return NULL;
  if (NULL == vec)  return NULL;
  if (vec->descr->type_num != NPY_UINT64) {
    fprintf(stderr, "allreducemulti descr type check failed \n");
    return NULL;                           /* needs to be float */
  }
  if (vec->nd!=1) {
    fprintf(stderr, "allreducemulti array not dimension 1\n");
    return NULL;
  }
  long L = vec->dimensions[0];
  cvec = (uint64_t *)vec->data;
  //  fprintf(stderr, "Received vector for allreducemulti\n");
									
  float *pBuf = (float *)bhdl;                                         /* get provided buffer */
  long j,numW=0;
  for (j=0;j<L;j+=2) 
    numW += cvec[j];                                                     /* compute number of floats to reduce */
  numW /= sizeof(float);                                           
  blcsnc_FloatGatherGPUTensors(pBuf,cvec,L);                           /* collect into cudahost buffer */
  blcsnc_Broadcast(pBuf,numW);
  blcsnc_FloatDistribGPUTensors(pBuf,cvec,L,scl_factor);
  return Py_BuildValue("l", 1);
}


/*******************************************************************************
 * Takes the handle and length of a blcpy float buffer and performs 
 * allreduce on it
 *******************************************************************************/
static PyObject *
pyblc_sncAllreduce(PyObject *self, PyObject *args) {
  long length;
  unsigned long ptr;

  /*fprintf(stderr," pyblc called\n");*/
  if (!PyArg_ParseTuple(args, "ll", &ptr,  &length))  return NULL;         /* get type and array objects */
  /*fprintf(stderr, "Parsed args \n");*/

  float *tgt = (float *)ptr;

  blcsnc_FloatAllreduce(tgt,length);

  /*long j;
    for (j=0; j<length;j++) {
    fprintf(stderr,"tgt[%ld]:%f\n",j,tgt[j]);
    }*/
  return Py_BuildValue("l", 1);  /* success */
}


/*******************************************************************************
 * Takes the handle and length of a blcpy float buffer and performs 
 * allreduce on it
 *******************************************************************************/
static PyObject *
pyblc_sncBroadcast(PyObject *self, PyObject *args) {
  long length;
  unsigned long ptr;

  /*fprintf(stderr," pyblc called\n");*/
  if (!PyArg_ParseTuple(args, "ll", &ptr,  &length))  return NULL;         /* get type and array objects */
  /*fprintf(stderr, "Parsed args \n");*/

  float *tgt = (float *)ptr;

  blcsnc_Broadcast(tgt,length);

  /*long j;
    for (j=0; j<length;j++) {
    fprintf(stderr,"tgt[%ld]:%f\n",j,tgt[j]);
    }*/
  return Py_BuildValue("l", 1);  /* success */
}





/******************************************************************************/
static PyObject *
pyblc_auxGetNPAptr(PyObject *self, PyObject *args) {
  PyArrayObject *vec;
  float *cvec;

  if (!PyArg_ParseTuple(args, "O!",&PyArray_Type, &vec))
    return NULL;
  if (NULL == vec)  return NULL;
  if (vec->descr->type_num != NPY_FLOAT) {
    fprintf(stderr, "pyblc_auxGetNPAptr descr type check failed \n");
    return NULL;                                                                /* needs to be float */
  }
  cvec = (float*)vec->data;                                                     /* input data */

  uint64_t r = (uint64_t)cvec;
  return Py_BuildValue("K",r);                                                  /* return address of buffer */
}

/******************************************************************************/
static PyObject *
pyblc_auxCuMemCopy(PyObject *self, PyObject *args) {
  unsigned long src,tgt,sz;
  if (!PyArg_ParseTuple(args, "lll",&tgt,&src,&sz))
    return NULL;
  float *pTgt = (float *)tgt, *pSrc = (float *)src;
  blcsnc_CuMemCopy(pTgt,pSrc,sz);
  return Py_BuildValue("K",0);                                                  /* return address of buffer */
}

/*******************************************************************************
 * Takes the handle and length of a blcpy buffer and performs 
 * allreduce on it with type arg
 *******************************************************************************/
static PyObject *
pyblc_sncN2Allreduce(PyObject *self, PyObject *args) {
  long length,type;
  unsigned long ptr;

  if (!PyArg_ParseTuple(args, "lll", &ptr,  &length, &type))  return NULL;         /* get type and array objects */
  void *tgt = (void *)ptr;
  blcsnc_N2Allreduce(tgt,length,type);
  return Py_BuildValue("l", 1);  /* success */
}

/*******************************************************************************
 * Takes the handle and length of a blcpy float buffer and performs 
 * broadcast
 *******************************************************************************/
static PyObject *
pyblc_sncN2Broadcast(PyObject *self, PyObject *args) {
  long length,type;
  unsigned long ptr;
  if (!PyArg_ParseTuple(args, "lll", &ptr,  &length, &type))  return NULL;         /* get type and array objects */
  void *tgt = (void *)ptr;

  blcsnc_N2Broadcast(tgt,length,type);

  return Py_BuildValue("l", 1);  /* success */
}

/*******************************************************************************/
static PyObject *
pyblc_sncGatherBuffers(PyObject *self, PyObject *args) {
  PyArrayObject *vec;
  uint64_t *cvec;
  unsigned long bhdl;
  
  if (!PyArg_ParseTuple(args, "O!l",&PyArray_Type,  &vec, &bhdl))
    return NULL;
  if (NULL == vec)  return NULL;
  if (vec->descr->type_num != NPY_UINT64) {
    fprintf(stderr, "GatherBuffers descr type check failed \n");
    return NULL;                           /* needs to be float */
  }
  if (vec->nd!=1) {
    fprintf(stderr, "GatherBuffers array not dimension 1\n");
    return NULL;
  }
  long L = vec->dimensions[0];
  cvec = (uint64_t *)vec->data;

  void *pBuf = (void *)bhdl;                                                    /* get provided buffer */
  blcsnc_GatherGPUTensors(pBuf,cvec,L);                                         /* collect into cudahost buffer */
  return Py_BuildValue("l", 1);
}


/*******************************************************************************/
static PyObject *
pyblc_sncDistribBuffers(PyObject *self, PyObject *args) { 
  PyArrayObject *vec;
  uint64_t *cvec;
  unsigned long bhdl;

  if (!PyArg_ParseTuple(args, "O!l",&PyArray_Type,  &vec, &bhdl))
    return NULL;
  if (NULL == vec)  return NULL;
  if (vec->descr->type_num != NPY_UINT64) {
    fprintf(stderr, "DistribBuffers descr type check failed \n");
    return NULL;                           /* needs to be float */
  }
  if (vec->nd!=1) {
    fprintf(stderr, "DistribBuffers array not dimension 1\n");
    return NULL;
  }
  long L = vec->dimensions[0];
  cvec = (uint64_t *)vec->data;
  //  fprintf(stderr, "Received vector for allreducemulti\n");
  
  void *pBuf = (void *)bhdl;                                         /* get provided buffer */
  blcsnc_DistribGPUTensors(pBuf,cvec,L);
  return Py_BuildValue("l", 1);
}

/*******************************************************************************
 * Takes a list of size, address, size, address, ... int64 numbers for buffers
 * on GPU, averages with 2 neighbours nearby (left and right), copies the results
 * from the supplied buffer into the fractured GPU locations supplied by the list.
 *******************************************************************************/
static PyObject *
pyblc_p2pSyncPushPullWeights(PyObject *self, PyObject *args){
  PyArrayObject *vec;
  uint64_t *cvec;
  unsigned long bhdl;
  if (!PyArg_ParseTuple(args, "O!l",&PyArray_Type,  &vec, &bhdl))
    return NULL;
  if (NULL == vec)  return NULL;
  if (vec->descr->type_num != NPY_UINT64) {
    fprintf(stderr, "sync p2p descr type check failed \n");
    return NULL;                           /* needs to be float */
  }
  if (vec->nd!=1) {
    fprintf(stderr, "syncp2p array not dimension 1\n");
    return NULL;
  }
  long L = vec->dimensions[0]; // L/2 is number of layers
  cvec = (uint64_t *)vec->data; // get the nparray that holds pairs of len, ptr
  //  fprintf(stderr, "Received vector for allreducemulti\n");

  float *pBuf = (float *) bhdl;
  long j,numW=0;
  for (j=0;j<L;j+=2)
    numW += cvec[j];                                                     /* compute number of floats to reduce */
  numW /= sizeof(float);
  //blcsnc_DeviceSync();
  float scl_factor = 1.0f/3.0f;
  blcsnc_FloatGatherGPUTensors(pBuf, cvec, L); // gather weights buffer from gpu to gpu pBuf, which is a flattened buffer
  syncp2p_blc_push_pull_weights(pBuf, numW); // Wei 2018-09-25, use *blc* interface, which is a unified interface
  blcsnc_FloatDistribGPUTensors(pBuf,cvec,L,scl_factor); // Wei: note we do averaging on CUDA by scl_factor 
  return Py_BuildValue("l", 1);
}

/*******************************************************************************
 * Takes a list of size, address, size, address, ... int64 numbers for buffers
 * on GPU, push the weights to the two neighbors. SyncP2PAdv push weights
 *******************************************************************************/
static PyObject *
pyblc_p2pSyncAdvPushWeights(PyObject *self, PyObject *args){
  PyArrayObject *vec;
  uint64_t *cvec;
  unsigned long bhdl;
  if (!PyArg_ParseTuple(args, "O!l",&PyArray_Type,  &vec, &bhdl))
    return NULL;
  if (NULL == vec)  return NULL;
  if (vec->descr->type_num != NPY_UINT64) {
    fprintf(stderr, "sync p2p descr type check failed \n");
    return NULL;                           /* needs to be float */
  }
  if (vec->nd!=1) {
    fprintf(stderr, "syncp2p array not dimension 1\n");
    return NULL;
  }
  long L = vec->dimensions[0]; // L/2 is number of layers
  cvec = (uint64_t *)vec->data; // get the nparray that holds pairs of len, ptr
  //  fprintf(stderr, "Received vector for allreducemulti\n");

  float *pBuf = (float *) bhdl;
  long j,numW=0;
  for (j=0;j<L;j+=2)
    numW += cvec[j];                                                     /* compute number of floats to reduce */
  numW /= sizeof(float);
  //blcsnc_DeviceSync(); // originally was here
  blcsnc_FloatGatherGPUTensors(pBuf, cvec, L); // gather weights buffer from gpu to gpu pBuf, which is a flattened buffer
  //blcsnc_DeviceSync();
  syncp2padv_blc_push_weights(pBuf, numW); // Wei 2018-09-25, use *blc* interface, which is a unified interface
  return Py_BuildValue("l", 1);
}

/*******************************************************************************
 * Takes a list of size, address, size, address, ... int64 numbers for buffers
 * on GPU, push the weights to the two neighbors. SyncP2PAdv pull weights
 *******************************************************************************/
int pyblc_syncp2padv_init_flag=0;
static PyObject *
pyblc_p2pSyncAdvPullWeights(PyObject *self, PyObject *args){
  PyArrayObject *vec;
  uint64_t *cvec;
  unsigned long bhdl;
  if (!PyArg_ParseTuple(args, "O!l",&PyArray_Type,  &vec, &bhdl))
    return NULL;
  if (NULL == vec)  return NULL;
  if (vec->descr->type_num != NPY_UINT64) {
    fprintf(stderr, "sync p2p descr type check failed \n");
    return NULL;                           /* needs to be float */
  }
  if (vec->nd!=1) {
    fprintf(stderr, "syncp2p array not dimension 1\n");
    return NULL;
  }
  long L = vec->dimensions[0]; // L/2 is number of layers
  cvec = (uint64_t *)vec->data; // get the nparray that holds pairs of len, ptr
  //  fprintf(stderr, "Received vector for allreducemulti\n");

  float *pBuf = (float *) bhdl;
  long j,numW=0;
  for (j=0;j<L;j+=2)
    numW += cvec[j];                                                     /* compute number of floats to reduce */
  numW /= sizeof(float);
  //blcsnc_DeviceSync();
  float scl_factor = 1.0f/syncp2padv_scaling_factor; // weiz, 2019-09-25, we use different scaling factor for half and full
  syncp2padv_blc_pull_weights(pBuf, numW); // Wei 2018-09-25, use *blc* interface, which is a unified interface
  if(pyblc_syncp2padv_init_flag == 1){
    blcsnc_FloatDistribGPUTensors(pBuf,cvec,L,scl_factor); // Wei: note we do averaging on CUDA by scl_factor
  }else{
    pyblc_syncp2padv_init_flag = 1;
    scl_factor = 1.0f/syncp2padv_scaling_factor;
    printf("syncp2padv_scaling_factor: %f, scl_factor: %f \n", syncp2padv_scaling_factor, scl_factor);
  }
  
  return Py_BuildValue("l", 1);
}

/*******************************************************************************
 * Takes a list of size, address, size, address, ... int64 numbers for buffers
 * on GPU. SyncP2PAdv pull weights
 *******************************************************************************/
static PyObject *
pyblc_p2pAsyncPullWeights(PyObject *self, PyObject *args){
  PyArrayObject *vec;
  uint64_t *cvec;
  unsigned long bhdl;
  if (!PyArg_ParseTuple(args, "O!l",&PyArray_Type,  &vec, &bhdl))
    return NULL;
  if (NULL == vec)  return NULL;
  if (vec->descr->type_num != NPY_UINT64) {
    fprintf(stderr, "async p2p descr type check failed \n");
    return NULL;                           /* needs to be float */
  }
  if (vec->nd!=1) {
    fprintf(stderr, "asyncp2p array not dimension 1\n");
    return NULL;
  }
  long L = vec->dimensions[0]; // L/2 is number of layers
  cvec = (uint64_t *)vec->data; // get the nparray that holds pairs of len, ptr
  //  fprintf(stderr, "Received vector for allreducemulti\n");

  float *pBuf = (float *) bhdl;
  long j,numW=0;
  for (j=0;j<L;j+=2)
    numW += cvec[j];                                                     /* compute number of floats to reduce */
  numW /= sizeof(float);
  //blcsnc_DeviceSync();

  float scl_factor = 1.0f;
  asyncp2p_blc_pull_weights(pBuf, numW); // Wei 2018-09-25, use *blc* interface, which is a unified interface
  blcsnc_FloatDistribGPUTensors(pBuf,cvec,L,scl_factor); // Wei: note we do averaging on CUDA by scl_factor

  return Py_BuildValue("l", 1);
}

/*******************************************************************************
 * Takes a list of size, address, size, address, ... int64 numbers for buffers
 * on GPU, push the weights to the two neighbors. SyncP2PAdv push weights
 *******************************************************************************/
static PyObject *
pyblc_p2pAsyncPushWeights(PyObject *self, PyObject *args){
  PyArrayObject *vec;
  uint64_t *cvec;
  unsigned long bhdl;
  if (!PyArg_ParseTuple(args, "O!l",&PyArray_Type,  &vec, &bhdl))
    return NULL;
  if (NULL == vec)  return NULL;
  if (vec->descr->type_num != NPY_UINT64) {
    fprintf(stderr, "sync p2p descr type check failed \n");
    return NULL;                           /* needs to be float */
  }
  if (vec->nd!=1) {
    fprintf(stderr, "syncp2p array not dimension 1\n");
    return NULL;
  }
  long L = vec->dimensions[0]; // L/2 is number of layers
  cvec = (uint64_t *)vec->data; // get the nparray that holds pairs of len, ptr
  //  fprintf(stderr, "Received vector for allreducemulti\n");

  float *pBuf = (float *) bhdl;
  long j,numW=0;
  for (j=0;j<L;j+=2)
    numW += cvec[j];                                                     /* compute number of floats to reduce */
  numW /= sizeof(float);
  //blcsnc_DeviceSync(); // originally was here
  blcsnc_FloatGatherGPUTensors(pBuf, cvec, L); // gather weights buffer from gpu to gpu pBuf, which is a flattened buffer
  //blcsnc_DeviceSync();
  asyncp2p_blc_push_weights(pBuf, numW); // Wei 2018-09-25, use *blc* interface, which is a unified interface, by 'unified', we mean in the python code, we only call push pull, w/o explicitly calling initialization code
  return Py_BuildValue("l", 1);
}

/*******************************************************************************
 * query how many epochs in asyncp2p
 *******************************************************************************/
static PyObject*
pyblc_p2pAsyncGetEpoch(PyObject *self, PyObject *args) {
  int epoch = asyncp2p_blc_get_epoch();
  return Py_BuildValue("i", epoch);
}

/*******************************************************************************
 * query how many MBs in asyncp2p
 *******************************************************************************/
static PyObject*
pyblc_p2pAsyncGetMBs(PyObject *self, PyObject *args) {
  int mbs = asyncp2p_blc_get_mbs();
  return Py_BuildValue("i", mbs);
}


/*******************************************************************************
 * Set how many minibatches to process per epoch in async p2p
 *******************************************************************************/
static PyObject*
pyblc_p2pAsyncSetMinibatchPerEpoch(PyObject *self, PyObject *args) {
  int mbpe;
  if (!PyArg_ParseTuple(args, "i",&mbpe))
    return NULL;
  asyncp2p_blc_set_minibatch_per_epoch(mbpe);
  return Py_BuildValue("l", 1);
}



/*******************************************************************************
 * Set total epochs in async p2p
 *******************************************************************************/
static PyObject*
pyblc_p2pAsyncSetTotalEpochs(PyObject *self, PyObject *args) {
  int totalEpochs;
  if (!PyArg_ParseTuple(args, "i",&totalEpochs))
    return NULL;
  asyncp2p_blc_set_total_epochs(totalEpochs);
  return Py_BuildValue("l", 1);
}


/******* start of asyncp2psuper *****/
/*******************************************************************************
 * Takes a list of size, address, size, address, ... int64 numbers for buffers
 * on GPU. AsyncP2PSuper pull weights
 *******************************************************************************/
static PyObject *
pyblc_p2pAsyncSuperPullWeights(PyObject *self, PyObject *args){
  PyArrayObject *vec;
  uint64_t *cvec;
  unsigned long bhdl;
  int groupSize; // added on 2019-03-17, how many learners in the nccl group
  if (!PyArg_ParseTuple(args, "O!li",&PyArray_Type,  &vec, &bhdl, &groupSize))
    return NULL;
  if (NULL == vec)  return NULL;
  if (vec->descr->type_num != NPY_UINT64) {
    fprintf(stderr, "async p2p descr type check failed \n");
    return NULL;                           /* needs to be float */
  }
  if (vec->nd!=1) {
    fprintf(stderr, "asyncp2p array not dimension 1\n");
    return NULL;
  }
  long L = vec->dimensions[0]; // L/2 is number of layers
  cvec = (uint64_t *)vec->data; // get the nparray that holds pairs of len, ptr
  //  fprintf(stderr, "Received vector for allreducemulti\n");

  float *pBuf = (float *) bhdl;
  long j,numW=0;
  for (j=0;j<L;j+=2)
    numW += cvec[j];                                                     /* compute number of floats to reduce */
  numW /= sizeof(float);
  //blcsnc_DeviceSync();

  float scl_factor = 1.0f;
  asyncp2psuper_blc_pull_weights(pBuf, numW, groupSize); // Wei 2018-09-25, use *blc* interface, which is a unified interface
  blcsnc_FloatDistribGPUTensors(pBuf,cvec,L,scl_factor); // Wei: note we do averaging on CUDA by scl_factor

  return Py_BuildValue("l", 1);
}

/*******************************************************************************
 * Takes a list of size, address, size, address, ... int64 numbers for buffers
 * on GPU, push the weights to the two neighbors. AsyncP2PSuper push weights
 *******************************************************************************/
static PyObject *
pyblc_p2pAsyncSuperPushWeights(PyObject *self, PyObject *args){
  PyArrayObject *vec;
  uint64_t *cvec;
  unsigned long bhdl;
  if (!PyArg_ParseTuple(args, "O!l",&PyArray_Type,  &vec, &bhdl))
    return NULL;
  if (NULL == vec)  return NULL;
  if (vec->descr->type_num != NPY_UINT64) {
    fprintf(stderr, "sync p2p descr type check failed \n");
    return NULL;                           /* needs to be float */
  }
  if (vec->nd!=1) {
    fprintf(stderr, "syncp2p array not dimension 1\n");
    return NULL;
  }
  long L = vec->dimensions[0]; // L/2 is number of layers
  cvec = (uint64_t *)vec->data; // get the nparray that holds pairs of len, ptr
  //  fprintf(stderr, "Received vector for allreducemulti\n");

  float *pBuf = (float *) bhdl;
  long j,numW=0;
  for (j=0;j<L;j+=2)
    numW += cvec[j];                                                     /* compute number of floats to reduce */
  numW /= sizeof(float);
  //blcsnc_DeviceSync(); // originally was here
  blcsnc_FloatGatherGPUTensors(pBuf, cvec, L); // gather weights buffer from gpu to gpu pBuf, which is a flattened buffer
  //blcsnc_DeviceSync();
  asyncp2psuper_blc_push_weights(pBuf, numW); // Wei 2018-09-25, use *blc* interface, which is a unified interface, by 'unified', we mean in the python code, we only call push pull, w/o explicitly calling initialization code
  return Py_BuildValue("l", 1);
}

/*******************************************************************************
 * query how many epochs in asyncp2psuper
 *******************************************************************************/
static PyObject*
pyblc_p2pAsyncSuperGetEpoch(PyObject *self, PyObject *args) {
  int epoch = asyncp2psuper_blc_get_epoch();
  return Py_BuildValue("i", epoch);
}

/*******************************************************************************
 * query how many MBs in asyncp2psuper
 *******************************************************************************/
static PyObject*
pyblc_p2pAsyncSuperGetMBs(PyObject *self, PyObject *args) {
  int mbs = asyncp2psuper_blc_get_mbs();
  return Py_BuildValue("i", mbs);
}


/*******************************************************************************
 * Set how many minibatches to process per epoch in asyncp2psuper
 *******************************************************************************/
static PyObject*
pyblc_p2pAsyncSuperSetMinibatchPerEpoch(PyObject *self, PyObject *args) {
  int mbpe;
  if (!PyArg_ParseTuple(args, "i",&mbpe))
    return NULL;
  asyncp2psuper_blc_set_minibatch_per_epoch(mbpe);
  return Py_BuildValue("l", 1);
}



/*******************************************************************************
 * Set total epochs in asyncp2psuper
 *******************************************************************************/
static PyObject*
pyblc_p2pAsyncSuperSetTotalEpochs(PyObject *self, PyObject *args) {
  int totalEpochs;
  if (!PyArg_ParseTuple(args, "i",&totalEpochs))
    return NULL;
  asyncp2psuper_blc_set_total_epochs(totalEpochs);
  return Py_BuildValue("l", 1);
}

/******* end of asyncp2psuper *****/

/******* start of asyncp2padv *****/
/*******************************************************************************
 * Initialize CPU states
 * lr:float
 * weightDecay:float
 * momentum:float
 * lrd:float
 * damp:float
 * nesterov:int 0,false, 1:true
 * elemNum:long
 *******************************************************************************/
static PyObject*
pyblc_p2pAsyncAdvInitCPUOptimizer(PyObject *self, PyObject *args) {
  float lr;
  float wd;
  float mom;
  float lrd;
  float damp;
  int nesterov;
  uint64_t elemNum;
  if (!PyArg_ParseTuple(args, "fffffil",&lr,&wd,&mom,&lrd,&damp, &nesterov,&elemNum))
    return NULL;
  asyncp2padv_blc_init_cpu_optimizer(lr, wd, mom, lrd, damp, nesterov, elemNum);

  return Py_BuildValue("l", 1);
}

/*******************************************************************************
 * p2pasyncadv pull weights
 *******************************************************************************/
static PyObject*
pyblc_p2pAsyncAdvPullWeights(PyObject *self, PyObject *args) {
  uint64_t data_ptr;
  uint64_t numel;
  if (!PyArg_ParseTuple(args, "ll",&data_ptr, &numel))// k is unsigned long, l is signed long
    return NULL;
  asyncp2padv_blc_pull_weights((float*)data_ptr, numel);
  return Py_BuildValue("l", 1);
}

/*******************************************************************************
 * p2pasyncadv push gradients
 *******************************************************************************/
static PyObject*
pyblc_p2pAsyncAdvPushGradients(PyObject *self, PyObject *args) {
  uint64_t data_ptr;
  uint64_t numel;
  if (!PyArg_ParseTuple(args, "ll",&data_ptr, &numel))// k is unsigned long, l is signed long
    return NULL;
  asyncp2padv_blc_push_gradients((float*)data_ptr, numel);
  return Py_BuildValue("l", 1);
}
/*******************************************************************************
 * query how many epochs in asyncp2padv
 *******************************************************************************/
static PyObject*
pyblc_p2pAsyncAdvGetEpoch(PyObject *self, PyObject *args) {
  int epoch = asyncp2padv_blc_get_epoch();
  return Py_BuildValue("i", epoch);
}


/*******************************************************************************
 * Set how many minibatches to process per epoch in asyncp2padv
 *******************************************************************************/
static PyObject*
pyblc_p2pAsyncAdvSetMinibatchPerEpoch(PyObject *self, PyObject *args) {
  int mbpe;
  if (!PyArg_ParseTuple(args, "i",&mbpe))
    return NULL;
  asyncp2padv_blc_set_minibatch_per_epoch(mbpe);
  return Py_BuildValue("l", 1);
}

/*******************************************************************************
 * Set total epochs in asyncp2padv
 *******************************************************************************/
static PyObject*
pyblc_p2pAsyncAdvSetTotalEpochs(PyObject *self, PyObject *args) {
  int totalEpochs;
  if (!PyArg_ParseTuple(args, "i",&totalEpochs))
    return NULL;
  asyncp2padv_blc_set_total_epochs(totalEpochs);
  return Py_BuildValue("l", 1);
}

/*******************************************************************************
 * Set extraLines in asyncp2padv, added 2019-01-10, so that we can
 * have pull_weights, push_gradients  w/ 4 other misc functions(e.g., set total minibatch, total epoch, mb per epoch, and setExtraLines
 *******************************************************************************/
static PyObject*
pyblc_p2pAsyncAdvSetExtraLines(PyObject *self, PyObject *args) {
  int extraLines;
  if (!PyArg_ParseTuple(args, "i",&extraLines))
    return NULL;
  asyncp2padv_blc_set_extralines(extraLines);
  return Py_BuildValue("l", 1);
}
/**end of asyncp2p adv*/

/*******************************************************************************
 * print a tensor from its data ptr and size
 *******************************************************************************/
static PyObject*
pyblc_p2pTensorPrint(PyObject *self, PyObject *args) {
  uint64_t data_ptr;
  int numel;
  if (!PyArg_ParseTuple(args, "ki",&data_ptr, &numel))// k is unsigned long, l is signed long
    return NULL;
  p2p_blc_print_tensor((float*)data_ptr, numel);
  return Py_BuildValue("l", 1);
}

/*******************************************************************************
 * print a tensor from its data ptr and size
 *******************************************************************************/
static PyObject*
pyblc_p2pWeiAllreduce(PyObject *self, PyObject *args) {
  uint64_t data_ptr;
  int numel;
  if (!PyArg_ParseTuple(args, "ki",&data_ptr, &numel))// k is unsigned long, l is signed long
    return NULL;
  allreduce((float *)data_ptr, numel);
  return Py_BuildValue("l", 1);
}

/*weiz added 2020-07-20, support allreduce max of tensor sizes, used for rnnt, the data types here a little rigid*/
static PyObject*
pyblc_p2pWeiAllreduceMax(PyObject *self, PyObject *args) {
	  uint64_t data_ptr;
	  int numel;
	  if (!PyArg_ParseTuple(args, "ki",&data_ptr, &numel))// k is unsigned long, l is signed long
	    return NULL;
	  allreduce_max(data_ptr, numel);
	  return Py_BuildValue("l", 1);
	}

/*******************************************************************************
 * print a tensor from its data ptr and size
 *******************************************************************************/
static PyObject*
pyblc_p2pWeiBcast(PyObject *self, PyObject *args) {
  uint64_t data_ptr;
  int numel;
  if (!PyArg_ParseTuple(args, "ki",&data_ptr, &numel))// k is unsigned long, l is signed long
    return NULL;
  bcast((float *)data_ptr, numel);
  return Py_BuildValue("l", 1);
}


/*******************************************************************************
 * Set up the method table
 *******************************************************************************/
static PyMethodDef PyblcMethods[] = {
//  {"ldrInit",pyblc_ldrinit,METH_VARARGS, "create a loader instance, returns handle"},
//  {"ldrInitWithBufs",pyblc_ldrinitWithBufs,METH_VARARGS, "create a loader instance using provided addresses, returns handle"},
//  {"ldrNextbatch",pyblc_ldrnextbatch,METH_VARARGS, "get next batch, returns np arrays of labels and tensors"},
//  {"ldrNextbatchWithBufs",pyblc_ldrnextbatchWithBufs,METH_VARARGS, "get next batch, returns np arrays of labels and tensors"},
//  {"ldrFinalize",pyblc_ldrfinalize,METH_VARARGS, "deconstructs loader instance"},
  {"sncQNranks",pyblc_sncQNranks,METH_VARARGS, "obtain number of ranks"},
  {"sncQRank",pyblc_sncQRank,METH_VARARGS, "obtain rank of process"},
  {"sncInitMPI",pyblc_sncInitMPI,METH_VARARGS, "Initialize MPI"},
  {"sncFinalizeMPI",pyblc_sncFinalizeMPI,METH_VARARGS, "Finalize MPI"},
  {"sncBarrier",pyblc_sncBarrier,METH_VARARGS, "World barrier"},
  {"sncPrepareCPUBuffer", pyblc_sncPrepareCPUBuffer, METH_VARARGS, "Prepare a blcpy buffer on host"},
  {"sncPrepareCudaHostBuffer", pyblc_sncPrepareCudaHostBuffer, METH_VARARGS, "Prepare a pinned blcpy buffer on host for cuda"},
  {"sncPrepareCudaDevBuffer", pyblc_sncPrepareCudaDevBuffer, METH_VARARGS, "Prepare a blcpy buffer on device for cuda"},
  {"sncWriteNPArrayToBuffer", pyblc_sncWriteNPArrayToBuffer, METH_VARARGS, "Write numpy array into section of buffer"},
  {"sncReadNPArrayFromBuffer", pyblc_sncReadNPArrayFromBuffer, METH_VARARGS, "Read section of buffer into numpy array"},
  {"sncAllreduce", pyblc_sncAllreduce, METH_VARARGS, "Reduce float array across all ranks"},
  {"sncBroadcast", pyblc_sncBroadcast, METH_VARARGS, "Broadcast rank 0 single buffer"},
  {"sncAllreducemulti", pyblc_sncAllreducemulti, METH_VARARGS," Reduce set of buffers across all ranks"},
  {"sncBroadcastmulti", pyblc_sncBroadcastmulti, METH_VARARGS," Broadcast rank 0 to all others using map"},
  {"sncAccessFloatBuffer", pyblc_sncAccessFloatBuffer, METH_VARARGS," Accesses element at index for host/CPU buffer handle"},
  {"sncGatherFloatBuffers", pyblc_sncGatherFloatBuffers, METH_VARARGS," Gathers content via map into buffer"},
  {"sncDistribFloatBuffers", pyblc_sncDistribFloatBuffers, METH_VARARGS," Distributes buffer as defined by map"},
  {"sncSubmitreducemulti", pyblc_sncSubmitallreducemulti, METH_VARARGS," submit background reduce set of buffers across all ranks"},
  {"sncWaitreducemulti", pyblc_sncWaitallreducemulti, METH_VARARGS," wait for background task"},
  {"sncRetrievereducemulti", pyblc_sncRetrieveallreducemulti, METH_VARARGS," collect result after wait back into weight buffers"},
  {"auxGetNPAptr", pyblc_auxGetNPAptr, METH_VARARGS," extract buffer address from numpy array "},
  {"auxCuMemCopy", pyblc_auxCuMemCopy, METH_VARARGS," wrapper around UVM cuda memcpy "},
  {"sncN2Allreduce", pyblc_sncN2Allreduce, METH_VARARGS," Single buffer sum reduction, with type arg float/half, num of elems"},
  {"sncN2Broadcast", pyblc_sncN2Broadcast, METH_VARARGS," Single buffer broadcast, type agnostic, size in bytes"},
  {"sncGatherBuffers", pyblc_sncGatherBuffers, METH_VARARGS," Gathers content via map into buffer, type agnostic, sizes in bytes"},
  {"sncDistribBuffers", pyblc_sncDistribBuffers, METH_VARARGS," Distributes buffer as defined by map, type agnostic, sizes in bytes"},

  /** syncp2p */
  {"p2p_syncPushPullWeights", pyblc_p2pSyncPushPullWeights, METH_VARARGS, " decentralized synchronous push and pull weights"},

  /** syncp2padv */
  {"p2p_syncAdvPushWeights", pyblc_p2pSyncAdvPushWeights, METH_VARARGS, " decentralized synchronous advanced push weights"},
  {"p2p_syncAdvPullWeights", pyblc_p2pSyncAdvPullWeights, METH_VARARGS, " decentralized synchronous advanced pull we\
	    ights"},
   /**asyncp2p*/
   {"p2p_asyncPushWeights", pyblc_p2pAsyncPushWeights, METH_VARARGS, " decentralized asynchronous (atom) push we\
		    ights"},
   {"p2p_asyncPullWeights", pyblc_p2pAsyncPullWeights, METH_VARARGS, " decentralized asynchronous (atom) pull we\
			    ights"},
  {"p2p_asyncGetEpoch", pyblc_p2pAsyncGetEpoch, METH_VARARGS, " decentralized asynchronous (atom) get epoch number"},
  {"p2p_asyncGetMBs", pyblc_p2pAsyncGetMBs, METH_VARARGS, " decentralized asynchronous (atom) get total minibatches"},
  {"p2p_asyncSetMinibatchPerEpoch", pyblc_p2pAsyncSetMinibatchPerEpoch, METH_VARARGS, " decentralized asynchronous (atom) set minibatch per epoch"},
  {"p2p_asyncSetTotalEpochs", pyblc_p2pAsyncSetTotalEpochs, METH_VARARGS, " decentralized asynchronous (atom) set total epochs"},

  /**asyncp2psuper, nccl on the same node, asyncp2p across nodes */
     {"p2p_asyncSuperPushWeights", pyblc_p2pAsyncSuperPushWeights, METH_VARARGS, " decentralized asynchronous (atom super) push we\
  		    ights"},
     {"p2p_asyncSuperPullWeights", pyblc_p2pAsyncSuperPullWeights, METH_VARARGS, " decentralized asynchronous (atom super) pull we\
  			    ights"},
    {"p2p_asyncSuperGetEpoch", pyblc_p2pAsyncSuperGetEpoch, METH_VARARGS, " decentralized asynchronous (atom super) get epoch number"},
    {"p2p_asyncSuperGetMBs", pyblc_p2pAsyncSuperGetMBs, METH_VARARGS, " decentralized asynchronous (atom super) get total minibatches"},
    {"p2p_asyncSuperSetMinibatchPerEpoch", pyblc_p2pAsyncSuperSetMinibatchPerEpoch, METH_VARARGS, " decentralized asynchronous (atom super) set minibatch per epoch"},
    {"p2p_asyncSuperSetTotalEpochs", pyblc_p2pAsyncSuperSetTotalEpochs, METH_VARARGS, " decentralized asynchronous (atom super) set total epochs"},



  /** asyncp2padv*/
  {"p2p_asyncAdvInitCPUOptimizer",  pyblc_p2pAsyncAdvInitCPUOptimizer, METH_VARARGS, "decentralized asynchronous (adv) initialize cpu optimizers "},
  {"p2p_asyncAdvSetMinibatchPerEpoch", pyblc_p2pAsyncAdvSetMinibatchPerEpoch, METH_VARARGS, " decentralized asynchronous (adv) set minibatch per epoch"},
  {"p2p_asyncAdvSetTotalEpochs", pyblc_p2pAsyncAdvSetTotalEpochs, METH_VARARGS, " decentralized asynchronous (adv) set total epochs"},
  {"p2p_asyncAdvSetExtraLines",pyblc_p2pAsyncAdvSetExtraLines, METH_VARARGS," decentralized asynchronous (adv) set extra lines, to enable different communication topology"},
  {"p2p_asyncAdvPullWeights", pyblc_p2pAsyncAdvPullWeights, METH_VARARGS, " decentralized asynchronous (adv) pull we\
  			    ights"},
  {"p2p_asyncAdvPushGradients", pyblc_p2pAsyncAdvPushGradients, METH_VARARGS, " decentralized asynchronous (adv) push gradients"},
  {"p2p_asyncAdvGetEpoch", pyblc_p2pAsyncAdvGetEpoch, METH_VARARGS, " decentralized asynchronous (adv) get epoch number"},
  


  {"p2p_tensorPrint", pyblc_p2pTensorPrint, METH_VARARGS, "print a tensor , given a ptr and size, print it "},
  {"p2p_weiAllreduce", pyblc_p2pWeiAllreduce, METH_VARARGS, "plain allreduce "},
  {"p2p_weiAllreduceMax", pyblc_p2pWeiAllreduceMax, METH_VARARGS, "allreduce for max "},/* 2020-07-20*/
  {"p2p_weiBcast", pyblc_p2pWeiBcast, METH_VARARGS, "plain broadcast "},
  
   
   {NULL,NULL,0,NULL}
};
/*python name, c name*/

#if PY_MAJOR_VERSION >= 3
static struct PyModuleDef pyblc = 
{
  PyModuleDef_HEAD_INIT,
  "pyblc",
  NULL,
  -1,
  PyblcMethods
};
#endif

static PyObject *pyblc_Error;

/*******************************************************************************
 * Function to initialize the model, creates an exception for error handling
 *******************************************************************************/
#if PY_MAJOR_VERSION >= 3
PyMODINIT_FUNC PyInit_pyblc(void)
#else
PyMODINIT_FUNC initpyblc(void)
#endif
{
    PyObject *m;

    import_array();
#if PY_MAJOR_VERSION >= 3
    m = PyModule_Create(&pyblc);
    return m;
#else
    m = Py_InitModule("pyblc", PyblcMethods);
    if (m == NULL)
        return;
#endif

    pyblc_Error = PyErr_NewException("pyblc.error", NULL, NULL);
    Py_INCREF(pyblc_Error);
    PyModule_AddObject(m, "error", pyblc_Error);
}






  
