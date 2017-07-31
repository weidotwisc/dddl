local M = { }

function M.parse(arg)
   local cmd = torch.CmdLine()
    cmd:text()
    cmd:text('dlcomm test script')
    cmd:text()
    cmd:text('Options:')
    ------------ General options --------------------
    cmd:option('-testType',     'allreduce', 'Options: allreduce | sgd')
    cmd:option('-testIter',     100, 'how many iterations')
    cmd:option('-testParamElmCnt', 10000, 'parameter element cnt')
    
   
    cmd:text()

    local opt = cmd:parse(arg or {})
    return opt
end

return M
