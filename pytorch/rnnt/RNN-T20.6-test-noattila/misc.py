# -------------------------------------------------
# Attila Speech Recognition Toolkit
#
# Module  : Miscellaneous Helper functions
# Author  : Hagen Soltau
# Date    : 05/29/2004
# $Id: misc.py,v 1.18 2013/10/15 14:21:48 hsoltau Exp $
#
# -------------------------------------------------

import glob, math, os, random, socket, stat, subprocess, sys, time, traceback

# -------------------------------------------------
# Check for file system consistency
# -------------------------------------------------

if os.path.abspath('dummy')[0] != os.sep:
    raise OSError("misc.py: Cannot locate absolute path")

# -------------------------------------------------
# makeDir
# -------------------------------------------------

def makeDir(name):
    if not os.path.isdir(name):
        try:
            os.makedirs(name)
        except:
            pass
    if not os.path.isdir(name):
        try:
            os.makedirs(name)
        except:
            pass
    if not os.path.isdir(name):
        try:
            os.makedirs(name)
        except:
            pass
    if not os.path.isdir(name):
        os.makedirs(name)
    return

# -------------------------------------------------
# findExt
# -------------------------------------------------

def findExt(name) :
    extL = ['.bz2','.gz','']
    for e in extL:
        if os.path.isfile(name+e):
            return name+e
    return name

# -------------------------------------------------
# waitFile
# -------------------------------------------------

def waitFile(name,sleep=20,delay=5) :
    print('INFO(misc)::waitFile waiting for',name)
    sys.stdout.flush()
    while True :
        if os.path.exists(name) :
            now  = time.time()
            mod = os.stat(name)[stat.ST_MTIME]
            if abs(mod-now) > delay :
                print('INFO(misc)::waitFile found      ',name)
                return
        time.sleep(sleep)

# -------------------------------------------------
# touchFile
# -------------------------------------------------

def touchFile(name) :
    f = open(name,'w')
    f.close()

# -------------------------------------------------
# gethost
# -------------------------------------------------

def gethost():
    return socket.gethostname()

# -------------------------------------------------
# memusage
# -------------------------------------------------

def memusage() :
    if sys.platform == 'win32':
        return 0
    try:
        # commands.getoutput can fail for very big jobs
        pid = os.getpid()
        cmd = "ps -p " + str(pid) + " -o \"%z\""
        mem = subprocess.getoutput(cmd).split()[1]
        return int(mem)
    except:
        return 0

# -------------------------------------------------
# freespace
# -------------------------------------------------

def freespace(dir):
    if not os.path.isdir(dir):
        return 0
    if sys.platform != 'win32':
        statFS = os.statvfs(dir)
        return statFS[0] * statFS[4]
    else:
        return 1000000000

# -------------------------------------------------
# info
# -------------------------------------------------

errorCnt   = 0
errorMax   = 1000
hotLogging = False

def info(mod,fct,msg):
    if True or errorHandler.getVerbosity() >= errorHandler.INFO_LOG: # weiz 2020-07-23 dirty trick to mask errorHandler
        if True or errorHandler.getTimestamp(): # weiz 2020-07-23 dirty trick
            stamp = time.strftime('%a %b %d %H:%M:%S %Z %Y    ')
        else:
            stamp = ''
        name = 'INFO(%s)' % mod
        print(stamp + name.ljust(26) + fct.ljust(26) + msg)
        if hotLogging:
            sys.stdout.flush()

def warn(mod,fct,msg):
    if errorHandler.getVerbosity() >= errorHandler.WARN_LOG:
        if errorHandler.getTimestamp():
            stamp = time.strftime('%a %b %d %H:%M:%S %Z %Y    ')
        else:
            stamp = ''
        name = 'WARN(%s)' % mod
        print(stamp + name.ljust(26) + fct.ljust(26) + msg)
        if hotLogging:
            sys.stdout.flush()

def error(mod,fct,msg):
    global errorCnt,errorMax
    errorCnt += 1
    if errorHandler.getVerbosity() >= errorHandler.ERROR_LOG:
        if errorHandler.getTimestamp():
            stamp = time.strftime('%a %b %d %H:%M:%S %Z %Y    ')
        else:
            stamp = ''
        name = 'ERROR(%s)' % mod
        print(stamp + name.ljust(26) + fct.ljust(26) + msg, file=sys.stdout)
        print(stamp + name.ljust(26) + fct.ljust(26) + msg, file=sys.stderr)
        if hotLogging:
            sys.stdout.flush()
            sys.stderr.flush()
        if sys.exc_info()[0]:
            traceback.print_exc()
    if errorCnt > errorMax:
        raise RuntimeError('PROGRAM TERMINATION. reached maximum number of errors %d'%errorCnt)

# -------------------------------------------------
# syncData : jid=0 reads data from other nodes
# -------------------------------------------------

# global port number
port = -1

# get optimal number of servers
def calcServer(jnr):
    if jnr < 10:
        return 1
    if jnr > 500:
        return int(math.pow(jnr,2/3.0))
    return int(math.pow(jnr,1/2.0))
        
def syncData(objL,jid,jnr,paramDir='./',itr=0,timeout=100000,level=0,verbose=True):
    global port,hotLogging
    logStatus  = hotLogging
    hotLogging = True
    serverN    = calcServer(jnr)
    hostname   = gethost()   
    myserver   = jid % serverN
    clientL    = [i for i in range(serverN,jnr) if (i%serverN) == myserver]
    clientN    = len(clientL)
    isServer   = (jid < serverN)
    start      = time.time()
    success    = False
    jobid      = sys.argv[0].replace(':','')
    
    objN = ''
    for o in objL:
        objN += str(o.__class__).split('\'')[1].split('.')[1] + ','
    objN = objN[:-1]

    if verbose:
        info('Misc','syncData','isServer= %d jid= %d jnr= %d serverN= %d myserver= %d clientN= %d objL= %s at %s'\
             %(isServer,jid,jnr,serverN,myserver,clientN,objN,time.asctime()))

    if isServer:
        while not success:
            if port == -1:
                port = random.randrange(1024,65535)
            name = '%s/%s:%d:%s:%d:itr=%s.level=%d.socket'%(paramDir,jobid,jid,hostname,port,str(itr),level)
            name = os.path.normpath(name)
            touchFile(name)
            if verbose:
                info('Misc','syncData','hostName= %s trying port= %d'%(hostname,port))
            try:
                si      = SocketInputStream(port)
                success = True
            except:
                error('Misc','syncData','hostName= %s port= %d failed'%(hostname,port))
                port    = -1
                success = False
                os.remove(name)
                time.sleep(3)                
                assert time.time()-start<timeout,'Misc.syncData SocketInput timeout after %.1f sec'%(time.time()-start)
        if verbose:
            info('Misc','syncData','created socket %s'%name)
        for clientX in range(clientN):
            time0  = time.time()
            client = si.wait(timeout)
            time1  = time.time()
            byteN  = si.count()
            for obj in objL:
                obj.read(si)
            time2 = time.time()
            byteN = si.count() - byteN
            if verbose:
                info('Misc','syncData','read from %s %d bytes in %.1f sec (waited %.1f sec)'%(client,byteN,time2-time1,time1-time0))
        os.remove(name)
    else:
        time0 = time.time()
        while not success:
            serverName = ''
            while not serverName:
                lst = glob.glob('%s/%s:%d:*:*:itr=%s.level=%d.socket'%(paramDir,jobid,myserver,str(itr),level))
                if lst:
                    serverName = os.path.normpath(lst[0])
                else:                   
                    time.sleep(2)
                assert time.time()-start<timeout,'Misc.syncData WaitForServer timeout after %.1f sec'%(time.time()-start)      
            serverHost = serverName.split(':')[2]
            serverPort = int(serverName.split(':')[3].split('.')[0])
            try:
                so = SocketOutputStream(serverHost,serverPort)
                success = True
            except:
                success    = False
                serverName = ''
                time.sleep(3)
                assert time.time()-start<timeout,'Misc.syncData SocketOutput timeout after %.1f sec'%(time.time()-start)
            if success:
                time1 = time.time()
                byteN = so.count()
                for obj in objL:
                    obj.write(so)
                    so.flush()
                time2 = time.time()
                byteN = so.count()-byteN
                if verbose:
                    info('Misc','syncData','write to %s %d bytes in %.1f sec (waited %.1f sec)'%(serverName,byteN,time2-time1,time1-time0))
    hotLogging = logStatus
    if serverN > 1 and isServer:
        level += 1
        syncData(objL,jid,serverN,paramDir,itr,timeout,level,verbose)
   
    return

# -------------------------------------------------
# syncModel : write model from jid=0 to other nodes
# -------------------------------------------------

def syncModel(objL,jid,jnr,paramDir='./',timeout=100000,itr=0,verbose=True):
    global port,hotLogging
    start      = time.time()
    hostname   = gethost()
    readN      = 0
    writeN     = 0
    logStatus  = hotLogging
    hotLogging = True
    jobid      = sys.argv[0].replace(':','')
    objN       = ''
    for o in objL:
        objN += str(o.__class__).split('\'')[1].split('.')[1] + ','
    objN = objN[:-1]

    if verbose:
        info('Misc','syncModel','jid= %d jnr= %d objL= %s at %s'%(jid,jnr,objN,time.asctime()))

    if jid != 0:
        success = False
        while not success:
            if port == -1:
                port = random.randrange(1024,65535)
            name = '%s/%s:%d:%s:%d:itr=%s.socket'%(paramDir,jobid,jid,hostname,port,str(itr))
            name = os.path.normpath(name)
            touchFile(name)
            if verbose:
                info('Misc','syncModel','hostName= %s trying port= %d'%(hostname,port))
            try:
                si      = SocketInputStream(port)
                success = True
            except:
                error('Misc','syncModel','hostName= %s port= %d failed'%(hostname,port))
                port    = -1
                success = False
                os.remove(name)
                time.sleep(3)
                assert time.time()-start<timeout,'Misc.syncModel SocketInput timeout after %.1f sec'%(time.time()-start)
        time0  = time.time()
        client = si.wait(timeout)
        time1  = time.time()
        byteN  = si.count()
        for obj in objL:
            obj.read(si)
        byteN = si.count()-byteN
        time2 = time.time()
        if verbose:
            info('Misc','syncModel','read from %s %d bytes in %.1f sec (waited %.1f sec)'%(client,byteN,time2-time1,time1-time0))  
        if os.path.exists(name):
            os.remove(name)
    if jid == 0:
        level    = 0
        myserver = 1
    else:
        level    = int(math.log(jid,2))+1
        myserver = int(math.pow(2,level))+jid
    while myserver < jnr:
        success = False
        time0  = time.time()
        while not success:
            serverName = ''
            while not serverName:
                lst = glob.glob('%s/%s:%d:*:*:itr=%s.socket'%(paramDir,jobid,myserver,str(itr)))
                if lst:
                    serverName = os.path.normpath(lst[0])
                else:                   
                    time.sleep(2)
                    assert time.time()-start<timeout,'Misc.syncModel WaitForServer timeout after %.1f sec'%(time.time()-start)    
            serverHost = serverName.split(':')[2]
            serverPort = int(serverName.split(':')[3].split('.')[0])
            try:
                so = SocketOutputStream(serverHost,serverPort)
                success = True
            except:
                success    = False
                serverName = ''
                time.sleep(3)
                assert time.time()-start<timeout,'Misc.syncModel OutputSocket timeout after %.1f sec'%(time.time()-start)
            if success:
                byteN = so.count()
                time1 = time.time()
                for obj in objL:
                    obj.write(so)
                    so.flush()
                time2 = time.time()
                byteN = so.count()-byteN
                if verbose:
                    info('Misc','syncModel','write to %s %d bytes in %.1f sec (waited %.1f sec)'%(serverName,byteN,time2-time1,time1-time0))
        level   += 1    
        myserver = int(math.pow(2,level))+jid
    hotLogging = logStatus
    return
