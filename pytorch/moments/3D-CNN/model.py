import torch
from torch import nn

from models import resnet, pre_act_resnet, wide_resnet, resnext, densenet, non_loc_resnet
from models.i3d import InceptionI3D

import cfg

def generate_model(opt):
    assert opt.model in ['i3d', 'resnet', 'preresnet', 'wideresnet', 'resnext', 'nlresnet', 'densenet']
    print('Initializing {} model (num_classes={})...'.format(opt.model, opt.n_classes))

    if opt.model == 'i3d':
  
        from models.i3d import get_fine_tuning_parameters

        model = InceptionI3D(
            num_classes=opt.n_classes,
            spatial_squeeze=True,
            final_endpoint='logits',
            in_channels=3,
            dropout_keep_prob=opt.dropout_keep_prob
        )

    elif opt.model == 'resnet':
        assert opt.model_depth in [10, 18, 34, 50, 101, 152, 200]

        from models.resnet import get_fine_tuning_parameters

        if opt.model_depth == 10:
            model = resnet.resnet10(
                num_classes=opt.n_classes,
                shortcut_type=opt.resnet_shortcut,
                sample_size=opt.sample_size,
                sample_duration=opt.sample_duration)
        elif opt.model_depth == 18:
            model = resnet.resnet18(
                num_classes=opt.n_classes,
                shortcut_type=opt.resnet_shortcut,
                sample_size=opt.sample_size,
                sample_duration=opt.sample_duration)
        elif opt.model_depth == 34:
            model = resnet.resnet34(
                num_classes=opt.n_classes,
                shortcut_type=opt.resnet_shortcut,
                sample_size=opt.sample_size,
                sample_duration=opt.sample_duration)
        elif opt.model_depth == 50:
            model = resnet.resnet50(
                num_classes=opt.n_classes,
                shortcut_type=opt.resnet_shortcut,
                sample_size=opt.sample_size,
                sample_duration=opt.sample_duration)
        elif opt.model_depth == 101:
            model = resnet.resnet101(
                num_classes=opt.n_classes,
                shortcut_type=opt.resnet_shortcut,
                sample_size=opt.sample_size,
                sample_duration=opt.sample_duration)
        elif opt.model_depth == 152:
            model = resnet.resnet152(
                num_classes=opt.n_classes,
                shortcut_type=opt.resnet_shortcut,
                sample_size=opt.sample_size,
                sample_duration=opt.sample_duration)
        elif opt.model_depth == 200:
            model = resnet.resnet200(
                num_classes=opt.n_classes,
                shortcut_type=opt.resnet_shortcut,
                sample_size=opt.sample_size,
                sample_duration=opt.sample_duration)
    elif opt.model == 'nlresnet':
        assert opt.model_depth in [50, 101, 152]

        from models.non_loc_resnet import get_fine_tuning_parameters

        if opt.model_depth == 50:
            model = non_loc_resnet.resnet50(
                num_classes=opt.n_classes,
                shortcut_type=opt.resnet_shortcut,
                sample_size=opt.sample_size,
                sample_duration=opt.sample_duration)
        elif opt.model_depth == 101:
            model = non_loc_resnet.resnet101(
                num_classes=opt.n_classes,
                shortcut_type=opt.resnet_shortcut,
                sample_size=opt.sample_size,
                sample_duration=opt.sample_duration)
        elif opt.model_depth == 152:
            model = non_loc_resnet.resnet152(
                num_classes=opt.n_classes,
                shortcut_type=opt.resnet_shortcut,
                sample_size=opt.sample_size,
                sample_duration=opt.sample_duration)
    elif opt.model == 'wideresnet':
        assert opt.model_depth in [50]

        from models.wide_resnet import get_fine_tuning_parameters

        if opt.model_depth == 50:
            model = wide_resnet.resnet50(
                num_classes=opt.n_classes,
                shortcut_type=opt.resnet_shortcut,
                k=opt.wide_resnet_k,
                sample_size=opt.sample_size,
                sample_duration=opt.sample_duration)
    elif opt.model == 'resnext':
        assert opt.model_depth in [50, 101, 152]

        from models.resnext import get_fine_tuning_parameters

        if opt.model_depth == 50:
            model = resnext.resnet50(
                num_classes=opt.n_classes,
                shortcut_type=opt.resnet_shortcut,
                cardinality=opt.resnext_cardinality,
                sample_size=opt.sample_size,
                sample_duration=opt.sample_duration)
        elif opt.model_depth == 101:
            model = resnext.resnet101(
                num_classes=opt.n_classes,
                shortcut_type=opt.resnet_shortcut,
                cardinality=opt.resnext_cardinality,
                sample_size=opt.sample_size,
                sample_duration=opt.sample_duration)
        elif opt.model_depth == 152:
            model = resnext.resnet152(
                num_classes=opt.n_classes,
                shortcut_type=opt.resnet_shortcut,
                cardinality=opt.resnext_cardinality,
                sample_size=opt.sample_size,
                sample_duration=opt.sample_duration)
    elif opt.model == 'preresnet':
        assert opt.model_depth in [18, 34, 50, 101, 152, 200]

        from models.pre_act_resnet import get_fine_tuning_parameters

        if opt.model_depth == 18:
            model = pre_act_resnet.resnet18(
                num_classes=opt.n_classes,
                shortcut_type=opt.resnet_shortcut,
                sample_size=opt.sample_size,
                sample_duration=opt.sample_duration)
        elif opt.model_depth == 34:
            model = pre_act_resnet.resnet34(
                num_classes=opt.n_classes,
                shortcut_type=opt.resnet_shortcut,
                sample_size=opt.sample_size,
                sample_duration=opt.sample_duration)
        elif opt.model_depth == 50:
            model = pre_act_resnet.resnet50(
                num_classes=opt.n_classes,
                shortcut_type=opt.resnet_shortcut,
                sample_size=opt.sample_size,
                sample_duration=opt.sample_duration)
        elif opt.model_depth == 101:
            model = pre_act_resnet.resnet101(
                num_classes=opt.n_classes,
                shortcut_type=opt.resnet_shortcut,
                sample_size=opt.sample_size,
                sample_duration=opt.sample_duration)
        elif opt.model_depth == 152:
            model = pre_act_resnet.resnet152(
                num_classes=opt.n_classes,
                shortcut_type=opt.resnet_shortcut,
                sample_size=opt.sample_size,
                sample_duration=opt.sample_duration)
        elif opt.model_depth == 200:
            model = pre_act_resnet.resnet200(
                num_classes=opt.n_classes,
                shortcut_type=opt.resnet_shortcut,
                sample_size=opt.sample_size,
                sample_duration=opt.sample_duration)
    elif opt.model == 'densenet':
        assert opt.model_depth in [121, 169, 201, 264]

        from models.densenet import get_fine_tuning_parameters

        if opt.model_depth == 121:
            model = densenet.densenet121(
                num_classes=opt.n_classes,
                sample_size=opt.sample_size,
                sample_duration=opt.sample_duration)
        elif opt.model_depth == 169:
            model = densenet.densenet169(
                num_classes=opt.n_classes,
                sample_size=opt.sample_size,
                sample_duration=opt.sample_duration)
        elif opt.model_depth == 201:
            model = densenet.densenet201(
                num_classes=opt.n_classes,
                sample_size=opt.sample_size,
                sample_duration=opt.sample_duration)
        elif opt.model_depth == 264:
            model = densenet.densenet264(
                num_classes=opt.n_classes,
                sample_size=opt.sample_size,
                sample_duration=opt.sample_duration)

    if not opt.no_cuda:
        if opt.model == 'i3d':
            if opt.pretrain_path:
                print('loading pretrained model {}'.format(opt.pretrain_path))
                pretrain = torch.load(opt.pretrain_path)
                model.load_state_dict(pretrain)

                # Setup finetuning layer for different number of classes
                # Note: the DataParallel adds 'module' dict to complicate things...
                print('Replacing model logits with {} output classes.'.format(opt.n_finetune_classes))
                model.replace_logits(opt.n_finetune_classes)

                # Setup which layers to train
                parameters_to_train = get_fine_tuning_parameters(model, opt.finetune_prefixes)
                model = model.cuda()
                # step 4 get  model on the right gpu
                if(cfg.sync_mode == cfg.DPT): # added 2019-06-12, when sync mode is SINGLE weiz
                    model = nn.DataParallel(model, device_ids=None)
                # end of step 4
                return model, parameters_to_train
            else:
                model = model.cuda()
                if(cfg.sync_mode == cfg.DPT):
                    model = nn.DataParallel(model, device_ids=None)
            return model

        else:
            model = model.cuda()
            if(opt.sync_mode == cfg.DPT):
                model = nn.DataParallel(model, device_ids=None)
            #print('data parallel working')
            if opt.pretrain_path:
                print('loading pretrained model {}'.format(opt.pretrain_path))
                pretrain = torch.load(opt.pretrain_path)
                pretrained_weights = pretrain['state_dict']
                print('!!!!')
                from collections import OrderedDict
                new_state_dict = OrderedDict()
                for k, v in pretrained_weights.items():
                    print(k)
                    name = k[7:] # remove 'module.' of dataparallel
                    print(name)
                    new_state_dict[name]=v
                print('!!!!')
                model.load_state_dict(new_state_dict)
                #model.load_state_dict(pretrained_weights)

                # Setup finetuning layer for different number of classes
                # Note: the DataParallel adds 'module' dict to complicate things...
                print('Replacing model logits with {} output classes.'.format(opt.n_finetune_classes))

                if opt.model == 'densenet':
                    if(opt.sync_mode == cfg.DPT):
                        model.module.classifier = nn.Linear(model.module.classifier.in_features, opt.n_finetune_classes)
                        model.module.classifier = model.module.classifier.cuda()
                    else:
                        model.classifier = nn.Linear(model.classifier.in_features, opt.n_finetune_classes)
                        model.classifier = model.classifier.cuda()
                        
                else:
                    if(opt.sync_mode == cfg.DPT):
                        model.module.fc = nn.Linear(model.module.fc.in_features, opt.n_finetune_classes)
                        model.module.fc = model.module.fc.cuda()
                    else:
                        model.fc = nn.Linear(model.fc.in_features, opt.n_finetune_classes)
                        model.fc = model.fc.cuda()

                # Setup which layers to train
                parameters_to_train = get_fine_tuning_parameters(model, opt.ft_begin_index)
                return model, parameters_to_train
    else:
        raise ValueError('CPU training not supported.')

    return model, model.parameters()
