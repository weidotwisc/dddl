import torch
import dddl as cfg # weiz 2021-01-24 just fake the cfg.rank here, as we don't reall need it in noise injection for imagenet
def weiz_gen_laplace(sz, scale):
    #print("sz laplace ", sz)
    m = torch.distributions.laplace.Laplace(torch.tensor(0.0), torch.tensor(scale))
    noise= m.sample(sz)
    noise=noise.cuda()
    return noise
    #print(noise)


# Algorithm 2 Laplace Mechanism w/ clamping
def algo2(model, b, gmin, gmax):
    for param in model.parameters():
        if param.requires_grad:
            #print(param.name, param.size(), param.grad.size(), param.grad.data.size())
            param.grad.data.clamp_(gmin, gmax)
            sz=param.size()
            scale=b*(gmax-gmin)
            noise=weiz_gen_laplace(sz, scale)
            param.grad.data.add_(noise)
            #param.data.add_(noise)

# generate normal distribution, size, mean, sigma
def weiz_gen_normal(sz, mean, sigma):
    m = torch.distributions.normal.Normal(torch.tensor(mean), torch.tensor(sigma))
    noise= m.sample(sz)
    noise=noise.cuda()
    return noise

# gaussian mechanism (clip after averaging)
# @param model: network
# @param s: sigma
# @param c: clipping
def algo4(model, s, c, args):
    # step 1: gradients clipping
    if(c!=0 and (args.stop_clipping is False)): # stop clipping flag added on 2020-02-02
        nn.utils.clip_grad_norm(model.parameters(), c)
    # step 2: add normal distribution
    for param in model.parameters():
        if param.requires_grad:
            sz=param.size()
            if(c==0):
                sigma=s
            else:
                sigma = s*c
            noise=weiz_gen_normal(sz, float(0), float(sigma))
            param.grad.data.add_(noise)
            
def weiz_perturb_grad(model, algo, args):
    if(algo==2):
        algo2(model, args.b, args.gmin, args.gmax)
    elif(algo==4):
        algo4(model, args.sigma, args.clipping, args)
    else:
        print("Algo ", algo, " is  not supported!")
        sys.exit(-1)
        
# add gaussian noise with std ssigma
def weiz_perturb_weights(model, sigma):
    for param in model.parameters():
        if param.requires_grad:
            #print(param.name, param.size(), param.grad.size(), param.grad.data.size())
            sz=param.size()
            noise=weiz_gen_normal(sz, float(0), float(sigma))
            param.data.add_(noise)
        
log_init_flag_grad=False
log_file_name_grad=""
log_file_grad=None

log_init_flag_weights=False
log_file_name_weights=""
log_file_weights=None

def weiz_log_stats_grad(min_val, max_val, norm_val, mean_val):
    global log_file_name_grad
    global log_init_flag_grad
    global log_file_grad
    if(log_init_flag_grad == False):
        log_file_name_grad="./stats/r"+str(cfg.rank)+".g.stats"
        log_file_grad= open(log_file_name_grad, "a")
        log_file_grad.write("%s\t%s\t%s\t%s\n"%("MIN", "MAX", "2-NORM", "MEAN"))
        log_init_flag_grad=True
    log_file_grad.write("%f\t%f\t%f\t%f\n"%(min_val, max_val, norm_val, mean_val))
    log_file_grad.flush()   
    
def weiz_log_stats_weights(min_val, max_val, norm_val, mean_val):
    global log_file_name_weights
    global log_init_flag_weights
    global log_file_weights
    if(log_init_flag_weights == False):
        log_file_name_weights="./stats/r"+str(cfg.rank)+".w.stats"
        log_file_weights = open(log_file_name_weights, "a")
        log_file_grad.write("%s\t%s\t%s\t%s\n"%("MIN", "MAX", "2-NORM", "MEAN"))
        log_init_flag_weights=True
    log_file_weights.write("%f\t%f\t%f\t%f\n"%(min_val, max_val, norm_val, mean_val))
    log_file_weights.flush()   
    
def weiz_stats_grad(net): # note it is model.parameters() that gets passed as argument                                                       
    # min                                                                                                                                    
    parameters=net.parameters()
    min_val =  min(p.grad.data.min() for p in parameters if p.requires_grad)

    # max                                                                                                                                    
    parameters=net.parameters()
    max_val = max(p.grad.data.max() for p in parameters if p.requires_grad)
    
    # mean (i.e. 1-norm)
    parameters=net.parameters()
    total_norm = 0
    norm_type=1
    numel=0
    for p in parameters:
        param_norm = p.grad.data.norm(norm_type)
        total_norm += param_norm.item() ** norm_type
        if(p.requires_grad):
            numel += torch.numel(p)
    total_norm = total_norm ** (1. / norm_type)
    mean_val = total_norm / numel
    
    # 2-norm                                                                                                                                 
    parameters=net.parameters()
    total_norm = 0
    norm_type=2
    for p in parameters:
        param_norm = p.grad.data.norm(norm_type)
        total_norm += param_norm.item() ** norm_type
    total_norm = total_norm ** (1. / norm_type)
    weiz_log_stats_grad(min_val, max_val, total_norm, mean_val)
    

def weiz_stats_weights(net): # note it is model.parameters() that gets passed as argument                                                       
    # min                                                                                                                                    
    parameters=net.parameters()
    min_val =  min(p.data.min() for p in parameters if p.requires_grad)

    # max                                                                                                                                    
    parameters=net.parameters()
    max_val = max(p.data.max() for p in parameters if p.requires_grad)
    
    # mean (i.e. 1-norm)
    parameters=net.parameters()
    total_norm = 0
    norm_type=1
    numel=0
    for p in parameters:
        if(p.requires_grad):
            param_norm = p.data.norm(norm_type)
            total_norm += param_norm.item() ** norm_type
            numel += torch.numel(p)
    total_norm = total_norm ** (1. / norm_type)
    mean_val = total_norm / numel

    # 2-norm                                                                                                                                 
    parameters=net.parameters()
    total_norm = 0
    norm_type=2
    for p in parameters:
        if(p.requires_grad):
            param_norm = p.data.norm(norm_type)
            total_norm += param_norm.item() ** norm_type
    total_norm = total_norm ** (1. / norm_type)
    weiz_log_stats_weights(min_val, max_val, total_norm, mean_val)
    

# return 2-norm of weights
def weiz_weights_norm_2(net):
    parameters=net.parameters()
    total_norm = 0
    norm_type=2
    for p in parameters:
        if(p.requires_grad):
            param_norm = p.data.norm(norm_type)
            total_norm += param_norm.item() ** norm_type
    total_norm = total_norm ** (1. / norm_type)
    return total_norm

def weiz_js_denoise(net, d, sigma, lr, c):
    norm_2 = weiz_weights_norm_2(net)
    scale = (d-2)*sigma*sigma*lr*lr*c*c/(norm_2*norm_2)
    scale = 1-scale
    #if(cfg.rank==0):
        #print("js scale", scale)
    parameters=net.parameters()
    for p in parameters:
        if(p.requires_grad):
            p.data.mul_(scale)
            
            
def weiz_th_denoise(net, d, sigma, lr, c):
    s= torch.sqrt(torch.log(torch.FloatTensor([d]))*2)
    #print("s ", s)
    lambd = sigma*lr*c*s
    print("labmd ", lambd)
    m=torch.nn.Softshrink(lambd.item())
    parameters = net.parameters()
    for p in parameters:
        if(p.requires_grad):
            tmp = m(p.data)
            p.data.copy_(tmp)
