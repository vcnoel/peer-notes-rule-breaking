"""Exact selected definitions from customer source; no runner/capture imports."""
def device_map_for(layers,gpus):
    if type(layers) is not int or type(gpus) is not int or layers<gpus or gpus<2:raise ValueError('valid multi-GPU layer map required')
    result={'model.embed_tokens':0,'model.rotary_emb':0,'model.norm':gpus-1,'lm_head':gpus-1}
    result.update({f'model.layers.{i}':min(gpus-1,i*gpus//layers) for i in range(layers)})
    return result
