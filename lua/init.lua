----------------------------------------------------------------------
-- ar - a package that provides simple api for ar
----------------------------------------------------------------------

-- local os = require 'os'
-- local io = require 'io'
require 'torch'

dlcomm = {}

--------------------------------------------------------------------------------
-- load all functions from lnexus
--------------------------------------------------------------------------------
local _ldlcomm = require 'libldlcomm'
-- import nexus packages directly
-- for k,v in pairs(_lnexus) do
--   nexus[k] = v
-- end

--------------------------------------------------------------------------------
-- create ar functions
--------------------------------------------------------------------------------
function dlcomm.init()
  _ldlcomm.init()
end

function dlcomm.init_mt()
  _ldlcomm.init_mt()
end


function dlcomm.finalize()
   _ldlcomm.finalize()
end

function dlcomm.get_rank()
  return _ldlcomm.get_rank()
end

function dlcomm.get_world_size()
   return _ldlcomm.get_world_size()
end

function dlcomm.bcast(t, cnt)
   _ldlcomm.bcast(t:storage(), cnt)
end


function dlcomm.allreduce(t, cnt)
   _ldlcomm.allreduce(t:storage(), cnt)
end

function dlcomm.syncp2p_init(cnt)
   _ldlcomm.syncp2p_init(cnt)
end

function dlcomm.syncp2p_push_pull_weights(t)
   _ldlcomm.syncp2p_push_pull_weights(t:storage())
end

function dlcomm.syncp2padv_init(cnt)
   _ldlcomm.syncp2padv_init(cnt)
end

function dlcomm.syncp2padv_push_weights(t)
   _ldlcomm.syncp2padv_push_weights(t:storage())
end

function dlcomm.syncp2padv_pull_weights(t)
   _ldlcomm.syncp2padv_pull_weights(t:storage())
end

function dlcomm.asyncp2p_init(cnt)
   _ldlcomm.asyncp2p_init(cnt)
end

function dlcomm.asyncp2p_init_wbuf(t)
   _ldlcomm.asyncp2p_push_weights(t:storage())
end

function dlcomm.asyncp2p_push_weights(t)
   _ldlcomm.asyncp2p_push_weights(t:storage())
end

function dlcomm.asyncp2p_pull_weights(t)
   _ldlcomm.asyncp2p_pull_weights(t:storage())
end

function dlcomm.asyncp2p_get_epoch()
   return _ldlcomm.asyncp2p_get_epoch()
end

function dlcomm.asyncp2p_set_minibatch_per_epoch(mbpe)
   _ldlcomm.asyncp2p_set_minibatch_per_epoch(mbpe)
end

function dlcomm.asyncp2p_set_total_epochs(e)
   return _ldlcomm.asyncp2p_set_total_epochs(e)
end

---- asyncp2padv ---
function dlcomm.asyncp2padv_init(cnt, extraLines)
   _ldlcomm.asyncp2padv_init(cnt, extraLines)
end

function dlcomm.asyncp2padv_init_wbuf(t)
   _ldlcomm.asyncp2padv_init_wbuf(t:storage())
end

function dlcomm.asyncp2padv_push_gradients(t)
   _ldlcomm.asyncp2padv_push_gradients(t:storage())
end

function dlcomm.asyncp2padv_pull_weights(t)
   _ldlcomm.asyncp2padv_pull_weights(t:storage())
end

function dlcomm.asyncp2padv_get_epoch()
   return _ldlcomm.asyncp2padv_get_epoch()
end

function dlcomm.asyncp2padv_set_minibatch_per_epoch(mbpe)
   _ldlcomm.asyncp2padv_set_minibatch_per_epoch(mbpe)
end

function dlcomm.asyncp2padv_set_total_epochs(e)
   return _ldlcomm.asyncp2padv_set_total_epochs(e)
end
---- end of asyncp2padv ---

--- beginning of optim_sgd



function dlcomm.optim_sgd_set_lr(lr)
   _ldlcomm.optim_sgd_set_lr(lr)
end

function dlcomm.optim_sgd_set_lrd(lrd)
   _ldlcomm.optim_sgd_set_lrd(lrd)
end

function dlcomm.optim_sgd_set_wd(wd)
   _ldlcomm.optim_sgd_set_wd(wd)
end

function dlcomm.optim_sgd_set_mom(mom)
   _ldlcomm.optim_sgd_set_mom(mom)
end

function dlcomm.optim_sgd_set_damp(damp)
   _ldlcomm.optim_sgd_set_damp(damp)
end

function dlcomm.optim_sgd_set_nesterov(nesterov)
   _ldlcomm.optim_sgd_set_nesterov(nesterov)
end

function dlcomm.optim_sgd_init(elemCnt)
   _ldlcomm.optim_sgd_init(elemCnt)
end


function dlcomm.optim_sgd_print()
   _ldlcomm.optim_sgd_print()
end

function dlcomm.optim_sgd(w, dfdx)
   _ldlcomm.optim_sgd(w:storage(), dfdx:storage())   
end



--- end of optim_sgd
return dlcomm

