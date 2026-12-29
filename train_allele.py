# -*- coding: utf-8 -*-

""" 
This script contains functions and training routines for latent-fusion model
tailored for immunomic features: HLA/KIR/TAP/MIC and variants that are relevant
in autoimmune conditions
"""

import numpy as np
import pandas as pd
import tensorflow as tf

import re


@tf.function
def kl_dist(y_pred, conf_targ):
    t_ref = tf.clip_by_value(conf_targ, tf.keras.backend.epsilon(), 1.0-tf.keras.backend.epsilon())
    t_ref = t_ref / tf.reduce_sum(t_ref)

    y_pred = tf.clip_by_value(y_pred, tf.keras.backend.epsilon(), 1.0-tf.keras.backend.epsilon())
    
    return tf.reduce_sum(y_pred*(tf.math.log(y_pred) - tf.math.log(t_ref)), axis=-1)

class LRSchedule(tf.keras.optimizers.schedules.LearningRateSchedule):

  def __init__(self, target_lr=1e-4, warm_step=500.0):
    self.initial_learning_rate = target_lr/tf.cast(warm_step, tf.float32)
    self.target_lr = target_lr
    self.warm_step = tf.cast(warm_step, tf.float32)

  def __call__(self, step):
      step_float = tf.cast(step, tf.float32)
      warmup_lr = (step_float + 1.0) * (self.target_lr / self.warm_step)
      
      return tf.cond(step_float < self.warm_step, lambda: warmup_lr, lambda: self.target_lr)
  def get_config(self):
      
      return {"target_lr": float(self.target_lr),
              "warm_step" : float(self.warm_step)}
@tf.function
def local_router_ent(y_pred):
    """Negative normalized entropy of a router's marginal expert assignment.

    Args:
        y_pred: 1-D tensor of unnormalized expert masses, obtained by averaging
            the router's (straight-through) one-hot output over batch and tokens.

    Returns:
        Scalar in [-1, 0]: -H(p) / log(n_experts), with p = y_pred renormalized
        to sum to 1. Equals -1.0 when all experts draw equal mass, 0.0 when all
        mass sits on a single expert.

    The sign is chosen so the value can be added straight to the training loss:
    minimizing it maximizes marginal entropy and so discourages the router from
    collapsing onto a few experts.
    """
    
    y_pred = y_pred / tf.reduce_sum(y_pred)
    y_pred = tf.clip_by_value(y_pred, tf.keras.backend.epsilon(), 1.0-tf.keras.backend.epsilon())
    
    return tf.reduce_sum(tf.multiply(y_pred, tf.math.log(y_pred)), axis=-1) / tf.math.log(tf.cast(tf.shape(y_pred)[0], dtype=tf.float32))

@tf.function(reduce_retracing=True)
def shuffle_assign(vector, r_mask=0.15, r_shuff=0.05, r_zero=0.1):
    r_vec, r_weight = random_assign(vector, r_mask, r_zero)
    rr_vec, rr_weight = random_shuffle(vector)
    
    merge_prob = tf.cast(tf.random.uniform(shape=(tf.shape(r_vec)[0], 1)) < r_shuff, dtype=tf.float32)
    
    merge_vec = merge_prob*tf.cast(rr_vec, dtype=tf.float32) + (1.0-merge_prob)*tf.cast(r_vec, dtype=tf.float32)
    merge_weight = merge_prob*rr_weight + (1.0-merge_prob)*r_weight
    
    return tf.cast(merge_vec, dtype=tf.int64), merge_weight
    
@tf.function(reduce_retracing=True)
def random_assign(vector, r_mask=0.15, r_zero=0.1):
    
    # Randomly set the masking to 100% with r_zero prob, or to none with 10%
    # or to r_mask
    u = tf.random.uniform(shape=[], dtype=tf.float32)
    r_mask = tf.where(u < r_zero, 1.0, tf.where(u < (r_zero + 0.1), 0.0, r_mask))
    
    random_values = tf.random.uniform(tf.shape(vector), dtype=tf.float32)
    
    rand_select = tf.math.less(random_values, r_mask)
    is_pad = tf.math.equal(vector, 0)    # Padding
    not_pad = tf.math.greater(vector, 0) # Valid Data

    mask_vector_indices = tf.math.logical_or(tf.math.logical_and(rand_select, not_pad), is_pad)

    indices_input = tf.where(mask_vector_indices)
    updated_vector = tf.tensor_scatter_nd_update(vector, indices_input, tf.ones(tf.shape(indices_input)[0], dtype=tf.int64))

    weight_vec = tf.cast(not_pad, dtype=tf.float32)
    weight_vec_indices = tf.where(tf.math.logical_and(rand_select, not_pad))
    updated_weight_vec = tf.tensor_scatter_nd_update(weight_vec, weight_vec_indices, tf.constant(10.0)*tf.ones(tf.shape(weight_vec_indices)[0], dtype=tf.float32))

    return updated_vector, updated_weight_vec

@tf.function(reduce_retracing=True)
def random_shuffle(vector):
    
    # Shuffle keeping pads at the end
    mask = tf.cast(vector > 0, dtype=tf.float32)
    noise = tf.random.uniform(tf.shape(vector)) * mask + (1.0 - mask) * 100.0 # This is to prevent padding tokens within sequence
    
    # Keep sos at the start
    is_sos = tf.cast(tf.math.equal(vector, 2), dtype=tf.float32)
    noise = noise + is_sos * -100.0
    
    random_indices = tf.argsort(noise, axis=1)
    shuff_vector = tf.gather(vector, random_indices, axis=1, batch_dims=1)
    
    # Apply masking logic
    is_pad = tf.math.equal(shuff_vector, 0)    # Padding
    not_pad = tf.math.greater(shuff_vector, 0) # Valid Data

    weight_vec = tf.cast(not_pad, dtype=tf.float32)
    
    # Update pad to mask
    indices_input = tf.where(is_pad)
    updated_vector = tf.tensor_scatter_nd_update(shuff_vector, indices_input, tf.ones(tf.shape(indices_input)[0], dtype=tf.int64))

    return updated_vector, weight_vec

@tf.function
def cust_loss_logcosh(y_true, y_pred):
    diff = y_true-y_pred
    logcosh = tf.math.reduce_sum(diff+tf.math.softplus(-2.0*diff)-tf.math.log(2.0), axis=-1)
    
    return logcosh

def cust_loss_mse(y_true, y_pred):

    return tf.math.reduce_mean(tf.math.square(y_true-y_pred), axis=-1)


def custom_standardize(input_string):
    
    text_uc = tf.strings.upper(input_string)
    
    return text_uc


def pp_string(s_max=100, s_min=1):

    def c_std(input_string):
        text_uc = [s.split(",") for s in input_string]
        for i in range(len(text_uc)):
            s_len = len(text_uc[i])
            if s_len > 0:
                if  s_len > (s_max-1):
                    text_uc[i] = ["<"] + [text_uc[i][s_idx] for s_idx in np.arange(s_max-1)] + [">"]
                else:
                    text_uc[i] = ["<"] + text_uc[i] + [">"]
            else:
                text_uc[i] = ["<>"]
        
        return [" ".join(s) for s in text_uc]
    
    return c_std

class TextProcess(tf.keras.layers.Layer):
    def __init__(self, c_std=None, t_dict=None, pad=None, r_mask=0.15, r_shuff=0.05, r_zero=0.1, seg_id=0, out_depth=3):
        super(TextProcess, self).__init__(name='text_input')
        
        self.vec = tf.keras.layers.TextVectorization(standardize=c_std, split='whitespace', output_mode="int", vocabulary=t_dict, output_sequence_length=pad)
        self.vec_count = tf.keras.layers.TextVectorization(standardize=c_std, split='whitespace', output_mode="count", vocabulary=t_dict)
        self.pad = pad
        self.r_mask_init = r_mask
        self.r_shuff_init = r_shuff
        self.r_zero_init = r_zero
        self.seg_id = seg_id
        self.out_depth = out_depth
        
    def call(self, inputs, training=False, r_mask=None, r_shuff=None, r_zero=None, multi_hot=False):
        """Vectorize one modality's token strings into encoder inputs and a target.

        Args:
            inputs: 1-D string tensor, one space-separated token sequence per
                sample, already wrapped in <...> by pp_string().
            training: if True apply corruption at the configured rates; if False
                all three rates are forced to 0 (clean pass).
            r_mask, r_shuff, r_zero: per-call overrides of the __init__ rates.
            multi_hot: selects how the fourth return value is built. True for
                the mutation gene/type streams, False for the allele streams.

        Returns a 4-tuple (ids, token_weights, segment_ids, target):

            ids: (batch, pad) int64 token ids, corrupted when training=True.
                Feed to the modality's Embedding. Note original padding has been
                rewritten to id 1, which is also the MASK id and TextVectorization's
                [UNK], so padded and masked positions are indistinguishable
                downstream and no attention mask is derived from them.

            token_weights: (batch, pad) float32 per-token loss weights -- 0 for
                original padding, 1 for untouched tokens, 10 for masked tokens.
                Currently unused: the training loop weights by modality presence
                (see segment_ids) instead of per token.

            segment_ids: (batch, pad) int64, equal to self.seg_id at every
                position of a sample that carries this modality and 0 for a
                sample that does not (detected as more than two non-pad tokens,
                i.e. more than the <> wrapper alone). Added to the token
                embedding as a modality tag, and reduce_sum(segment_ids) > 0 is
                what the training loop uses as the per-sample presence mask.

            target: reconstruction target.
                multi_hot=False -> (batch, vocab+1, 3): one-hot over per-allele
                    copy number {0, 1, 2}, from count-mode vectorization of the
                    uncorrupted input. This is what the allele decoders predict.
                multi_hot=True  -> (batch, pad, out_depth): one-hot of `ids`,
                    hence of the *corrupted* sequence when training=True. The
                    training loop does not use it; the mutation target comes
                    from a separate multi-hot TextVectorization (out_vec) over
                    the combined GENE_consequence tag vocabulary.

        Because the int and count vectorizers are built from the same vocabulary
        but reserve different numbers of special tokens, the two sides differ in
        width: int mode yields ids 0..len(vocab)+1, count mode yields
        len(vocab)+1 columns. Size embeddings from the former, decoder queries
        from the latter.
        """
        vec = self.vec(inputs)
        
        current_r_mask = r_mask if r_mask is not None else self.r_mask_init
        current_r_shuff = r_shuff if r_shuff is not None else self.r_shuff_init
        current_r_zero = r_zero if r_zero is not None else self.r_zero_init
        
        if training:
            vec_up, w_vec = shuffle_assign(vec, current_r_mask, current_r_shuff, current_r_zero)
        else:
            vec_up, w_vec = shuffle_assign(vec, 0.0, 0.0, 0.0)
        
        vec_seg = tf.cast(tf.expand_dims(tf.cast(tf.reduce_sum(tf.cast(vec > 0, dtype=tf.float32), axis=-1) > 2, dtype=tf.float32), axis=-1) * self.seg_id * tf.ones(shape=(tf.shape(vec_up)[0], tf.shape(vec_up)[1])), dtype=tf.int64)
        
        
        if multi_hot:
            return vec_up, w_vec, vec_seg, tf.one_hot(vec_up, depth=self.out_depth)
        else:
            local_vec = tf.cast(self.vec_count(inputs), dtype=tf.int32)
            return vec_up, w_vec, vec_seg, tf.one_hot(local_vec, depth=self.out_depth)

@tf.function
def cust_loss_logcosh(y_true, y_pred):
    diff = y_true-y_pred
    logcosh = tf.math.reduce_sum(diff+tf.math.softplus(-2.0*diff)-tf.math.log(2.0), axis=-1)
    
    return logcosh

def cust_loss_mse(y_true, y_pred):

    return tf.math.reduce_mean(tf.math.square(y_true-y_pred), axis=-1)

def cce_w_allele(y_true, y_pred, y_weight, feat_w):
    y_pred = tf.clip_by_value(y_pred, tf.keras.backend.epsilon(), 1.0-tf.keras.backend.epsilon())
    loss = tf.reduce_sum(tf.reduce_sum(-1.0*tf.math.multiply(y_true, tf.math.log(y_pred))*feat_w, axis=-1)*y_weight)/tf.math.maximum(tf.reduce_sum(y_weight), 1.0)
    
    return loss

def cce_w(y_true, y_pred, y_weight):
    y_pred = tf.clip_by_value(y_pred, tf.keras.backend.epsilon(), 1.0-tf.keras.backend.epsilon())
    bce = -1.0*(tf.math.multiply(y_true, tf.math.log(y_pred)) + tf.math.multiply(1.0-y_true, tf.math.log(1.0-y_pred)))
    loss = tf.reduce_sum(tf.reduce_mean(bce, axis=-1, keepdims=True)*y_weight)/tf.math.maximum(tf.reduce_sum(y_weight), 1.0)
    
    return loss

def cce_wq(freq_w):
    inv_weights = 1.0/(tf.cast(freq_w, tf.float32) + 1e-7)
    inv_weights = inv_weights / tf.reduce_mean(inv_weights)
    weight_tensor = tf.expand_dims(inv_weights, axis=0)
    
    @tf.function
    def local_cce_w(y_true, y_pred):
        y_pred = tf.clip_by_value(y_pred, tf.keras.backend.epsilon(), 1.0-tf.keras.backend.epsilon())
        y_true = (y_true*(1.0-0.05))+(0.05/tf.cast(tf.shape(y_pred)[1], tf.float32))
        
        cce = -1.0*tf.math.multiply(y_true, tf.math.log(y_pred))
        
        return tf.math.reduce_sum(cce*weight_tensor, axis=-1)
    
    return local_cce_w

def cce(y_true, y_pred):
    y_pred = tf.clip_by_value(y_pred, tf.keras.backend.epsilon(), 1.0-tf.keras.backend.epsilon())
    loss = tf.reduce_mean(tf.reduce_sum(-1.0*tf.math.multiply(y_true, tf.math.log(y_pred)), axis=-1))
    
    return loss


def custom_standardize(input_string):
    
    text_uc = tf.strings.upper(input_string)
    
    return text_uc


def c_split(input_string):
    ss = []
    for s in input_string:
        kir = " ".join(re.findall('(KIR[^,\s]+)', s))
        hla = " ".join(re.findall('(HLA-[^,\s]+)', s))
        tap = " ".join(re.findall('(TAP[^,\s]+)', s))
        mic = " ".join(re.findall('(MIC[^,\s]+)', s))
        
        ss.append(pd.DataFrame({'hla' : [hla],
                                'kir' : [kir],
                                'tap' : [tap],
                                'mic' : [mic]}))
    
    ss = pd.concat(ss, ignore_index=True)
    
    # Get tokens
    t_dict = dict()
    
    ss_t = dict()
    for s in ss['hla']:
        local_s = s.split(" ")
        for local_ss in local_s:
            ss_t[local_ss] = 1
    
    ss_t = list(set(list(ss_t.keys())) - set(['']))
    ss_t.sort()
    t_dict['hla'] = ["<", ">"] + ss_t
    
    ss_t = dict()
    for s in ss['kir']:
        local_s = s.split(" ")
        for local_ss in local_s:
            ss_t[local_ss] = 1
    
    ss_t = list(set(list(ss_t.keys())) - set(['']))
    ss_t.sort()
    t_dict['kir'] = ["<", ">"] +ss_t
    
    ss_t = dict()
    for s in ss['tap']:
        local_s = s.split(" ")
        for local_ss in local_s:
            ss_t[local_ss] = 1
    
    ss_t = list(set(list(ss_t.keys())) - set(['']))
    ss_t.sort()
    t_dict['tap'] = ["<", ">"] +ss_t
    
    ss_t = dict()
    for s in ss['mic']:
        local_s = s.split(" ")
        for local_ss in local_s:
            ss_t[local_ss] = 1
    
    ss_t = list(set(list(ss_t.keys())) - set(['']))
    ss_t.sort()
    t_dict['mic'] = ["<", ">"] +ss_t

    return ss, t_dict

def m_split(input_string):
    ss = []
    for s in input_string:
        local_g = " ".join([g_s.split("_")[0] for g_s in s.split(',')])
        local_m = " ".join(["_".join(g_s.split("_")[1:]) for g_s in s.split(',')])
        
        ss.append(pd.DataFrame({'gene' : [local_g],
                                'type' : [local_m]}))
    
    ss = pd.concat(ss, ignore_index=True)
    
    # Get tokens
    t_dict = dict()
    
    ss_t = dict()
    for s in ss['gene']:
        local_s = s.split(" ")
        for local_ss in local_s:
            ss_t[local_ss] = 1
    
    ss_m = dict()
    for s in ss['type']:
        local_s = s.split(" ")
        for local_ss in local_s:
            ss_m[local_ss] = 1
    
    ss_t = list(set(list(ss_t.keys())) - set(['']))
    ss_m = list(set(list(ss_m.keys())) - set(['']))
    
    ss_t.sort()
    ss_m.sort()
    
    t_dict['gene'] = ["<", ">"] + ss_t
    t_dict['type'] = ["<", ">"] + ss_m

    return ss, t_dict

class SReg(tf.keras.layers.Layer):
    """Spectral normalization of a dense kernel, with the trailing spectrum lifted.

    Tracks the leading k-dimensional singular subspace of a weight matrix by
    power iteration with QR re-orthogonalization, carrying the basis across
    training steps in the non-trainable variable `u`, and rewrites the kernel as

        W' = W / s_max  +  U diag(l_boost * (1 - s_i / s_max) * sign(s_i)) V^T

    The first term is ordinary spectral normalization: it sets the largest
    singular value to 1 and so bounds the layer's Lipschitz constant. The second
    adds mass back to the tracked directions in inverse proportion to their
    current magnitude -- nothing for s_1, close to l_boost for the smallest --
    flattening the top-k spectrum instead of letting s_1 dominate. The intent is
    to stop a discriminator from collapsing onto a single direction while still
    bounding its gain.

    Args:
        k: number of singular directions tracked and lifted.
        n_iter: power iterations per training step after warm-up.
        l_boost: strength of the lift; 0 reduces this to plain spectral
            normalization.

    Notes:
        - The first training call runs 500 iterations to converge `u` from a
          random orthonormal start (guarded by `init_done`), so that step is slow.
        - Only the leading k directions are reshaped; the remaining spectrum is
          merely rescaled by 1/s_max.
        - s_i are estimates from a truncated, approximate SVD and are only as
          accurate as the iteration has converged; with n_iter=1 they lag the
          weights during fast training.
        - `u` is stop_gradient'd, as is V, so gradients flow only through the
          explicit W terms.
        - `u` is created lazily on the first call, from the runtime shape of the
          kernel. Creating a tf.Variable inside a traced function is fragile;
          build the layer eagerly once before wrapping the model in tf.function.
    """

    def __init__(self, k=3, n_iter=1, l_boost=0.1, name='spectral_reg', **kwargs):
        super(SReg, self).__init__(name=name)
        
        self.u = None
        self.k = k
        self.n_iter = n_iter
        self.l_boost = l_boost
        self.init_done = tf.Variable(True, trainable=False, name='init_done')
        
    def get_orth_mat(self, shape=None):
        
        random_matrix = tf.random.normal(shape=shape)
        q, _ = tf.linalg.qr(random_matrix)
        
        return q
    
    def call(self, w, training=False):
        
        w_shape = tf.shape(w)
        
        if tf.rank(w) > 2:
            w_reshaped = tf.reshape(w, (-1, w_shape[-1]))
        else:
            w_reshaped = w
        
        if self.u is None:
            self.u = tf.Variable(initial_value=self.get_orth_mat((tf.shape(w_reshaped)[0], self.k)), trainable=False, name=f'{self.name}_u')
        
        u_hat = self.u
        u_hat = tf.stop_gradient(u_hat)
        
        if training:
            def pow_iter(iterations):
                u_curr = u_hat
                for _ in tf.range(iterations):
                    tf.autograph.experimental.set_loop_options(shape_invariants=[(u_curr, tf.TensorShape([None, self.k]))])
                    
                    # V step
                    v_raw = tf.matmul(tf.transpose(w_reshaped), u_curr)
                    v_orth, _ = tf.linalg.qr(v_raw)
                    v_orth = tf.stop_gradient(v_orth)
                    
                    # U step
                    u_raw = tf.matmul(w_reshaped, v_orth)
                    u_curr, _ = tf.linalg.qr(u_raw)
                    u_curr = tf.stop_gradient(u_curr)

                    u_curr.set_shape([None, self.k])

                return u_curr
            
            new_u = tf.cond(self.init_done,
                            lambda: pow_iter(500), # warm-up
                            lambda: pow_iter(self.n_iter))
            
            with tf.control_dependencies([self.u.assign(new_u), self.init_done.assign(False)]):
                u_hat = tf.identity(new_u)

        # Normalize
        v_raw = tf.matmul(tf.transpose(w_reshaped), u_hat)
        v_orth, _ = tf.linalg.qr(v_raw)
        v_orth = tf.stop_gradient(v_orth)
        
        w_projected = tf.matmul(tf.transpose(u_hat), tf.matmul(w_reshaped, v_orth))
        current_sigmas = tf.linalg.diag_part(w_projected)
        current_sigmas_sign = 1.0*tf.sign(current_sigmas)
        
        current_sigmas = tf.abs(current_sigmas)
        
        # Normalize singular values
        sigma_max = tf.maximum(tf.reduce_max(current_sigmas), 1e-12)
        sigma_norm = current_sigmas / sigma_max
        
        # Normalize the weight matrix
        w_norm = w_reshaped/sigma_max
        
        # Up-scale secondary singular values
        sigma_delta = self.l_boost*(1.0-sigma_norm)
        
        w_delta = tf.matmul(tf.matmul(u_hat, tf.linalg.diag(sigma_delta*current_sigmas_sign)), tf.transpose(v_orth))
        
        return tf.reshape(w_norm + w_delta, w_shape)


class SRegDense(tf.keras.layers.Dense):
    def __init__(self, units, k=3, n_iter=100, l_boost=0.1, **kwargs):
        super(SRegDense, self).__init__(units, **kwargs)
        self.sreg_helper = SReg(k=k, n_iter=n_iter, l_boost=l_boost)

    def call(self, inputs, training=False):
        kernel_norm = self.sreg_helper(self.kernel, training=training)
        
        outputs = tf.matmul(inputs, kernel_norm)
        
        if self.use_bias:
            outputs = tf.nn.bias_add(outputs, self.bias)
        
        if self.activation is not None:
            outputs = self.activation(outputs)
            
        return outputs
    
    @property
    def singular_values(self):

        w = self.kernel
        if tf.rank(w) > 2:
            w = tf.reshape(w, (-1, tf.shape(w)[-1]))
            
        u = self.sreg_helper.u
        # Get V
        v_raw = tf.matmul(tf.transpose(w), u)
        v_orth, _ = tf.linalg.qr(v_raw)
        
        # Project
        w_proj = tf.matmul(tf.transpose(u), tf.matmul(w, v_orth))
        
        return tf.abs(tf.linalg.diag_part(w_proj))


class AEDiscriminatorX(tf.keras.Model):
    def __init__(self, out_dim=None, h_dims=None, activation='softmax', d_rate=0.1, **kwargs):
        super(AEDiscriminatorX, self).__init__(name="ae_disc", **kwargs)
        
        reg_config = {'k': 5, 'n_iter': 1, 'l_boost': 0.1}
        reg_config_out = {'k': 1, 'n_iter': 1, 'l_boost': 0.1}
        
        self.proj = tf.keras.layers.Dense(512, activation='linear', name='disc_proj')
        self.h = SRegDense(h_dims[0], name='disc_h', activation='gelu', **reg_config)
        self.hh = SRegDense(h_dims[1], name='disc_hh', activation='gelu', **reg_config)
        self.out = SRegDense(out_dim, name='disc_out', activation='linear', **reg_config_out)
        self.act = tf.keras.layers.Activation(activation)

        self.drop = tf.keras.layers.Dropout(rate=d_rate)
        
    def call(self, inputs, training=False):
        
        proj = self.proj(self.drop(inputs, training=training))
        h = self.h(self.drop(proj, training=training), training=training)
        hh = self.hh(self.drop(h, training=training), training=training)
        out = self.out(self.drop(hh, training=training), training=training)
        out_soft = self.act(out)
        
        return out_soft, out

class AttentionBlock(tf.keras.layers.Layer):
    def __init__(self, n_head=8, key_dim=64, value_dim=512, dropout=0.1, name='att', **kwargs):
        super(AttentionBlock, self).__init__(name=name)
        
        self.mha = tf.keras.layers.MultiHeadAttention(n_head, key_dim, value_dim // n_head, dropout=0.1, name=f'{name}_mha')
        self.ffn_h = tf.keras.layers.Dense(value_dim*2, activation='gelu', name=f'{name}_ffn_h')
        self.ffn = tf.keras.layers.Dense(value_dim, activation='linear', name=f'{name}_ffn')
        
        self.q_norm = tf.keras.layers.LayerNormalization(name=f'{name}_q_lnorm', axis=-1)
        self.k_norm = tf.keras.layers.LayerNormalization(name=f'{name}_k_lnorm', axis=-1)
        self.mha_norm = tf.keras.layers.LayerNormalization(name=f'{name}_mha_lnorm', axis=-1)

        self.drop = tf.keras.layers.Dropout(rate=dropout, name=f'{name}_drop')
    
    def call(self, query, key, training=False):
        
        q_norm = self.q_norm(query)
        k_norm = self.k_norm(key)
        
        att = self.mha(q_norm, k_norm, training=training)
        att_res = tf.math.add(query, att)
        att_res_norm = self.mha_norm(att_res)
        
        ffn_h = self.ffn_h(self.drop(att_res_norm, training=training))
        ffn = self.ffn(self.drop(ffn_h, training=training))
        ffn_resid = tf.math.add(att_res, ffn)
        
        return ffn_resid

class GumbelRouter(tf.keras.layers.Layer):
    def __init__(self, num_experts, k=3, reg_rate=1.0, name="gumbel_router", **kwargs):
        super(GumbelRouter, self).__init__(**kwargs)
        self.num_experts = num_experts
        self.w_gate = tf.keras.layers.Dense(num_experts, name=f"{name}_rw")
        self.k = k
        self.reg_rate = reg_rate

    def call(self, inputs, temp=1.0, training=False):
        logits = self.w_gate(inputs)
        
        if training:
            u = tf.random.uniform(tf.shape(logits), minval=0, maxval=1)
            gumbel_noise = -tf.math.log(-tf.math.log(u + 1e-20) + 1e-20)
            
            y = (logits + gumbel_noise)/temp
            y_soft = tf.nn.softmax(y, axis=-1)
            values, indices = tf.math.top_k(y_soft, k=self.k, sorted=False)
            
            y_hard = tf.one_hot(indices, depth=self.num_experts, dtype=tf.float32)
            y_soft_exp = tf.expand_dims(y_soft, axis=1)
            
            router_output = tf.stop_gradient(y_hard - y_soft_exp) + y_soft_exp
            
        else:
            y = logits
            y_soft = tf.nn.softmax(y, axis=-1)
            values, indices = tf.math.top_k(y_soft, k=self.k, sorted=False)
            
            router_output = tf.one_hot(indices, depth=self.num_experts, dtype=tf.float32)
        
        ent_loss = local_router_ent(tf.reduce_mean(router_output, axis=[0, 1]))

        return router_output, self.reg_rate*ent_loss


class GumbelRouterFFN(tf.keras.layers.Layer):
    def __init__(self, num_experts, k=3, reg_rate=1.0, name="gumbel_router_ffn", **kwargs):
        super(GumbelRouterFFN, self).__init__(**kwargs)
        self.num_experts = num_experts
        self.w_gate = tf.keras.layers.Dense(num_experts, name=f"{name}_rw")
        self.k = k
        self.reg_rate = reg_rate

    def call(self, inputs, temp=1.0, training=False):
        logits = self.w_gate(inputs)
        
        if training:
            u = tf.random.uniform(tf.shape(logits), minval=0, maxval=1)
            gumbel_noise = -tf.math.log(-tf.math.log(u + 1e-20) + 1e-20)
            y = (logits + gumbel_noise)/temp
        else:
            y = logits
        
        top_k_logits, indices = tf.math.top_k(y, k=self.k, sorted=False)
        y_hard = tf.one_hot(indices, depth=self.num_experts, dtype=tf.float32)
        top_k_gates = tf.expand_dims(tf.nn.softmax(top_k_logits, axis=-1), axis=-1)
        router_output = tf.reduce_sum(y_hard*top_k_gates, axis=2)
        
        ent_loss = local_router_ent(tf.reduce_mean(router_output, axis=[0, 1]))

        return router_output, self.reg_rate*ent_loss


class MoEAttention(tf.keras.layers.Layer):
    """ Custom MoE layer with set and token level expert selection. Capacity needs to be adjusted depending on the average number of tokens per observation"""
    def __init__(self, num_heads=64, k_dim=32, v_dim=384, k=12, num_heads_ffn=10, k_ffn=2, c_ratio=1, capacity=4096, dropout=0.1, decay_rate=0.9999, name="mix_att", **kwargs):
        super(MoEAttention, self).__init__(**kwargs)
        
        self.num_heads = num_heads
        self.num_heads_ffn = num_heads_ffn
        self.key_dim = k_dim
        self.value_dim = v_dim
        self.value_n_dim = v_dim // k
        self.capacity = capacity
        self.scale = tf.math.sqrt(tf.cast(self.key_dim, tf.float32))
        self.k = k
        self.k_ffn = k_ffn
        self.decay_rate = decay_rate
        
        # Attention
        self.W_q = self.add_weight(shape=(self.num_heads, self.value_dim, self.key_dim), initializer='glorot_normal', trainable=True, name=f"{name}_Wq")
        self.W_k = self.add_weight(shape=(self.num_heads, self.value_dim, self.key_dim), initializer='glorot_normal', trainable=True, name=f"{name}_Wk")
        self.W_v = self.add_weight(shape=(self.num_heads, self.value_dim, self.value_n_dim), initializer='glorot_normal', trainable=True, name=f"{name}_Wv")
        
        # FFN
        self.W_up_ffn = self.add_weight(shape=(self.num_heads_ffn, self.value_dim, self.value_dim*c_ratio), initializer='glorot_normal', trainable=True, name=f"{name}_W_up")
        self.W_proj_ffn = self.add_weight(shape=(self.num_heads_ffn, self.value_dim*c_ratio, self.value_dim), initializer='glorot_normal', trainable=True, name=f"{name}_W_proj")

        # Router
        self.router_gumbel = GumbelRouter(self.num_heads, k=self.k, name=f"{name}_moe_gumbel")
        
        self.router_dense_ffn = tf.keras.layers.Dense(self.key_dim, activation='gelu', name=f"{name}_moe_router_dense_ffn")
        self.router_gumbel_ffn = GumbelRouterFFN(self.num_heads_ffn, k=self.k_ffn, name=f"{name}_moe_gumbel_ffn")
        
        self.attn_dropout = tf.keras.layers.Dropout(rate=0.1, name=f"{name}_attn_dropout")
        self.drop = tf.keras.layers.Dropout(rate=dropout, name=f"{name}_dropout")
        
        self.q_norm = tf.keras.layers.LayerNormalization(axis=-1, name=f"{name}_q_norm")
        self.k_norm = tf.keras.layers.LayerNormalization(axis=-1, name=f"{name}_k_norm")
        self.ffn_norm = tf.keras.layers.LayerNormalization(axis=-1, name=f"{name}_ffn_norm")
        
        self.decay_counter = tf.Variable(initial_value=0.0, name=f"{name}_gate_block_decay", trainable=False)

    def call(self, query, key, training=False):
        
        b_size = tf.shape(query)[0]
        kv_len = tf.shape(query)[1]
        
        # Norm
        q_norm = self.q_norm(query)
        k_norm = self.k_norm(key)
        
        # Router
        router_dense = tf.reduce_mean(q_norm, axis=1)
        moe_t = 0.7 + 0.6*(self.decay_rate**self.decay_counter)
        gate_indices, ent_loss = self.router_gumbel(router_dense, temp=moe_t, training=training)

        # Select
        top_W_q = tf.einsum('BTN,NVK->BTVK', gate_indices, self.W_q)
        top_W_k = tf.einsum('BTN,NVK->BTVK', gate_indices, self.W_k)
        top_W_v = tf.einsum('BTN,NVK->BTVK', gate_indices, self.W_v)
        
        q = tf.einsum('BIV,BTVK->BITK', q_norm, top_W_q)
        k = tf.einsum('BIV,BTVK->BITK', k_norm, top_W_k)
        v = tf.einsum('BIV,BTVK->BITK', k_norm, top_W_v)

        scores = tf.nn.softmax(tf.einsum('BINK,BJNK->BINJ', q, k) / self.scale, axis=-1)
        context_vec = tf.reshape(tf.einsum('BINJ,BJNV->BINV', self.attn_dropout(scores, training=training), v), [b_size, kv_len, -1])
        c_vec = tf.math.add(query, context_vec)
        
        # FFN (Sparse)
        cnn_norm = self.drop(self.ffn_norm(c_vec), training=training)
        
        router_dense_ffn = self.router_dense_ffn(cnn_norm)
        gates, ent_loss_ffn = self.router_gumbel_ffn(router_dense_ffn, temp=moe_t, training=training)
        
        # Token Gathering
        n_tokens = b_size * kv_len
        e_experts = self.num_heads_ffn
        
        x_flat = tf.reshape(cnn_norm, (n_tokens, self.value_dim))
        gates_flat = tf.reshape(gates, (n_tokens, e_experts))
        
        # Mask boolean of routed token assignments
        mask = tf.cast(gates_flat > 0, tf.int32)
        
        # Compute positions
        positions = tf.cumsum(mask, axis=0) * mask
        
        # Capacity Limit
        valid_mask = tf.cast(positions > 0, tf.int32) * tf.cast(positions <= self.capacity, tf.int32)
        valid_indices = tf.cast(tf.where(valid_mask == 1), dtype=tf.int32)
        
        token_indices = valid_indices[:, 0]
        expert_indices = valid_indices[:, 1]
        position_indices = tf.gather_nd(positions, valid_indices) - 1 # 0-indexed for scatter
        
        gathered_tokens = tf.gather(x_flat, token_indices)
        scatter_coords = tf.stack([expert_indices, position_indices], axis=-1)
        
        # Scatter
        expert_buffers = tf.scatter_nd(
            scatter_coords,
            gathered_tokens,
            shape=(e_experts, self.capacity, self.value_dim)
        )
        
        # Einsum
        hidden = tf.nn.gelu(tf.einsum('ECD,EDH->ECH', expert_buffers, self.W_up_ffn))
        out_buffers = tf.einsum('ECH,EHD->ECD', hidden, self.W_proj_ffn)
        
        # Gather
        valid_out_tokens = tf.gather_nd(out_buffers, scatter_coords)
        
        valid_gates = tf.gather_nd(gates_flat, valid_indices)
        valid_out_tokens = valid_out_tokens * tf.expand_dims(valid_gates, axis=-1)
        
        # Scatter back
        proj_flat = tf.scatter_nd(
            tf.expand_dims(token_indices, axis=-1),
            valid_out_tokens,
            shape=(n_tokens, self.value_dim)
        )
        
        proj = tf.reshape(proj_flat, (b_size, kv_len, self.value_dim))
        output = tf.math.add(c_vec, proj)
        
        if training:
            self.decay_counter.assign_add(1.0)
        
        return output, (ent_loss + ent_loss_ffn)/2.0

class HLAKIR(tf.keras.Model):
    """ 
    Main model class incorporating the MoE layers for a latent fusion architecture for deep clustering
    based on gumbel router.
    ! Difficult to tune
    """

    def __init__(self, h_dim=256, n_moe=32, k_moe=8, r_drop=0.1, t_dims=None, **kwargs):
        super(HLAKIR, self).__init__(**kwargs)
        
        self.hla_emb = tf.keras.layers.Embedding(t_dims[0], 192, name='hla_embedding')
        self.kir_emb = tf.keras.layers.Embedding(t_dims[1], 192, name='kir_embedding')
        self.tap_emb = tf.keras.layers.Embedding(t_dims[2], 192, name='tap_embedding')
        self.mic_emb = tf.keras.layers.Embedding(t_dims[3], 192, name='mic_embedding')
        self.gene_emb = tf.keras.layers.Embedding(t_dims[4], 96, name='gene_embedding')
        self.type_emb = tf.keras.layers.Embedding(t_dims[4], 96, name='type_embedding')
        
        self.emb_s = tf.keras.layers.Embedding(6, 32, name='embedding_s')
        
        self.hla_x_proj = tf.keras.layers.Dense(224, activation='linear', name='hla_x_proj')
        self.kir_x_proj = tf.keras.layers.Dense(224, activation='linear', name='kir_x_proj')
        self.tap_x_proj = tf.keras.layers.Dense(224, activation='linear', name='tap_x_proj')
        self.mic_x_proj = tf.keras.layers.Dense(224, activation='linear', name='mic_x_proj')
        self.mut_x_proj = tf.keras.layers.Dense(224, activation='linear', name='mut_x_proj')

        self.hla_norm = tf.keras.layers.LayerNormalization(name='hla_norm')
        self.kir_norm = tf.keras.layers.LayerNormalization(name='kir_norm')
        self.tap_norm = tf.keras.layers.LayerNormalization(name='tap_norm')
        self.mic_norm = tf.keras.layers.LayerNormalization(name='mic_norm')
        self.mut_norm = tf.keras.layers.LayerNormalization(name='mut_norm')
        
        self.lat = self.add_weight(shape=(1, 32, h_dim), initializer=tf.keras.initializers.TruncatedNormal(), trainable=True, name='lat')
        self.lat_att = AttentionBlock(8, 32, h_dim, dropout=r_drop, name='lat_att')
        
        self.h = MoEAttention(n_moe, 32, h_dim, dropout=r_drop, k=k_moe, c_ratio=2, name='h')
        self.router_gumbel = GumbelRouter(32, k=1, name="cluster_gumbel")
        self.clust_emb = tf.keras.layers.Dense(32*256, name="cluster_emb")
        
        self.q_hla = self.add_weight(shape=(1, t_dims[0], 64), initializer=tf.keras.initializers.TruncatedNormal(), trainable=True, name='q_hla')
        self.q_kir = self.add_weight(shape=(1, t_dims[1], 64), initializer=tf.keras.initializers.TruncatedNormal(), trainable=True, name='q_kir')
        self.q_tap = self.add_weight(shape=(1, t_dims[2], 64), initializer=tf.keras.initializers.TruncatedNormal(), trainable=True, name='q_tap')
        self.q_mic = self.add_weight(shape=(1, t_dims[3], 64), initializer=tf.keras.initializers.TruncatedNormal(), trainable=True, name='q_mic')
        self.q_mut = self.add_weight(shape=(1, t_dims[6], 64), initializer=tf.keras.initializers.TruncatedNormal(), trainable=True, name='q_mut')
        
        self.hla_out = AttentionBlock(1, 32, 64, dropout=r_drop, name='hla_out')
        self.kir_out = AttentionBlock(1, 32, 64, dropout=r_drop, name='kir_out')
        self.tap_out = AttentionBlock(1, 32, 64, dropout=r_drop, name='tap_out')
        self.mic_out = AttentionBlock(1, 32, 64, dropout=r_drop, name='mic_out')
        self.mut_out = AttentionBlock(1, 32, 64, dropout=r_drop, name='mut_out')
        
        self.hla_proj_h = tf.keras.layers.Dense(128, activation='gelu', name='hla_proj_h')
        self.kir_proj_h = tf.keras.layers.Dense(128, activation='gelu', name='kir_proj_h')
        self.tap_proj_h = tf.keras.layers.Dense(128, activation='gelu', name='tap_proj_h')
        self.mic_proj_h = tf.keras.layers.Dense(128, activation='gelu', name='mic_proj_h')
        self.mut_proj_h = tf.keras.layers.Dense(128, activation='gelu', name='mut_proj_h')
        
        self.hla_proj = tf.keras.layers.Dense(3, activation='softmax', name='hla_proj')
        self.kir_proj = tf.keras.layers.Dense(3, activation='softmax', name='kir_proj')
        self.tap_proj = tf.keras.layers.Dense(3, activation='softmax', name='tap_proj')
        self.mic_proj = tf.keras.layers.Dense(3, activation='softmax', name='mic_proj')
        self.mut_proj = tf.keras.layers.Dense(1, activation='sigmoid', name='mut_proj')

    @tf.function(reduce_retracing=True)
    def call(self, x, s, training=False):
        b_size = tf.shape(x[0])[0]
        
        # Vector Embeddings
        hla_emb = self.hla_emb(x[0])
        kir_emb = self.kir_emb(x[1])
        tap_emb = self.tap_emb(x[2])
        mic_emb = self.mic_emb(x[3])
        gene_emb = self.gene_emb(x[4])
        type_emb = self.type_emb(x[5])
        
        # Segment Embeddings
        hla_emb_s = self.emb_s(s[0])
        kir_emb_s = self.emb_s(s[1])
        tap_emb_s = self.emb_s(s[2])
        mic_emb_s = self.emb_s(s[3])
        gene_emb_s = self.emb_s(s[4])
        
        # Concatenate
        hla_emb_m = self.hla_norm(self.hla_x_proj(tf.concat([hla_emb, hla_emb_s], axis=-1)))
        kir_emb_m = self.kir_norm(self.kir_x_proj(tf.concat([kir_emb, kir_emb_s], axis=-1)))
        tap_emb_m = self.tap_norm(self.tap_x_proj(tf.concat([tap_emb, tap_emb_s], axis=-1)))
        mic_emb_m = self.mic_norm(self.mic_x_proj(tf.concat([mic_emb, mic_emb_s], axis=-1)))
        
        mut_emb = self.mut_norm(self.mut_x_proj(tf.concat([gene_emb, type_emb, gene_emb_s], axis=-1)))
        
        # Merge
        x_in = tf.concat([hla_emb_m, kir_emb_m, tap_emb_m, mic_emb_m, mut_emb], axis=1)
        
        lat = tf.tile(self.lat, (b_size, 1, 1))
        
        lat_att = self.lat_att(lat, x_in, training=training)
        h, h_reg = self.h(lat_att, lat_att, training=training)
        
        # Route / Cluster
        gate_indices, ent_loss = self.router_gumbel(tf.reshape(h, [b_size, -1]), temp=1.0, training=training)
        clust_emb = tf.reshape(self.clust_emb(gate_indices), [b_size, 32, 256])

        # Decode
        q_hla = tf.tile(self.q_hla, (b_size, 1, 1))
        q_kir = tf.tile(self.q_kir, (b_size, 1, 1))
        q_tap = tf.tile(self.q_tap, (b_size, 1, 1))
        q_mic = tf.tile(self.q_mic, (b_size, 1, 1))
        q_mut = tf.tile(self.q_mut, (b_size, 1, 1))

        hla_out = self.hla_out(q_hla, clust_emb)
        kir_out = self.kir_out(q_kir, clust_emb)
        tap_out = self.tap_out(q_tap, clust_emb)
        mic_out = self.mic_out(q_mic, clust_emb)
        mut_out = self.mut_out(q_mut, clust_emb)
        
        hla_proj = self.hla_proj(self.hla_proj_h(hla_out))
        kir_proj = self.kir_proj(self.kir_proj_h(kir_out))
        tap_proj = self.tap_proj(self.tap_proj_h(tap_out))
        mic_proj = self.mic_proj(self.mic_proj_h(mic_out))
        mut_proj = self.mut_proj(self.mut_proj_h(mut_out))
        
        reg = 0.5*(h_reg + ent_loss)

        return [hla_proj, kir_proj, tap_proj, mic_proj, mut_proj], reg, [h, gate_indices, clust_emb]


class HLAKIRCont(tf.keras.Model):
    """ 
    Main model class incorporating the MoE layers for a latent fusion architecture for coupling with a 
    downstream clustering model, GMM works fine.
    Relatively easy and robust to tune as opposed to the deep-clustering version
    """
    
    def __init__(self, h_dim=256, n_moe=32, k_moe=8, r_drop=0.1, t_dims=None, **kwargs):
        super(HLAKIRCont, self).__init__(**kwargs)
        
        self.hla_emb = tf.keras.layers.Embedding(t_dims[0], 192, name='hla_embedding')
        self.kir_emb = tf.keras.layers.Embedding(t_dims[1], 192, name='kir_embedding')
        self.tap_emb = tf.keras.layers.Embedding(t_dims[2], 192, name='tap_embedding')
        self.mic_emb = tf.keras.layers.Embedding(t_dims[3], 192, name='mic_embedding')
        self.gene_emb = tf.keras.layers.Embedding(t_dims[4], 96, name='gene_embedding')
        self.type_emb = tf.keras.layers.Embedding(t_dims[4], 96, name='type_embedding')
        
        self.emb_s = tf.keras.layers.Embedding(6, 32, name='embedding_s')
        
        self.hla_x_proj = tf.keras.layers.Dense(224, activation='linear', name='hla_x_proj')
        self.kir_x_proj = tf.keras.layers.Dense(224, activation='linear', name='kir_x_proj')
        self.tap_x_proj = tf.keras.layers.Dense(224, activation='linear', name='tap_x_proj')
        self.mic_x_proj = tf.keras.layers.Dense(224, activation='linear', name='mic_x_proj')
        self.mut_x_proj = tf.keras.layers.Dense(224, activation='linear', name='mut_x_proj')

        self.hla_norm = tf.keras.layers.LayerNormalization(name='hla_norm')
        self.kir_norm = tf.keras.layers.LayerNormalization(name='kir_norm')
        self.tap_norm = tf.keras.layers.LayerNormalization(name='tap_norm')
        self.mic_norm = tf.keras.layers.LayerNormalization(name='mic_norm')
        self.mut_norm = tf.keras.layers.LayerNormalization(name='mut_norm')
        
        self.lat = self.add_weight(shape=(1, 32, h_dim), initializer=tf.keras.initializers.TruncatedNormal(), trainable=True, name='lat')
        self.lat_att = AttentionBlock(8, 32, h_dim, dropout=r_drop, name='lat_att')
        
        self.h = MoEAttention(n_moe, 32, h_dim, dropout=r_drop, k=k_moe, c_ratio=2, name='h')
        
        self.q_hla = self.add_weight(shape=(1, t_dims[0], 64), initializer=tf.keras.initializers.TruncatedNormal(), trainable=True, name='q_hla')
        self.q_kir = self.add_weight(shape=(1, t_dims[1], 64), initializer=tf.keras.initializers.TruncatedNormal(), trainable=True, name='q_kir')
        self.q_tap = self.add_weight(shape=(1, t_dims[2], 64), initializer=tf.keras.initializers.TruncatedNormal(), trainable=True, name='q_tap')
        self.q_mic = self.add_weight(shape=(1, t_dims[3], 64), initializer=tf.keras.initializers.TruncatedNormal(), trainable=True, name='q_mic')
        self.q_mut = self.add_weight(shape=(1, t_dims[6], 64), initializer=tf.keras.initializers.TruncatedNormal(), trainable=True, name='q_mut')
        
        self.hla_out = AttentionBlock(1, 32, 64, dropout=r_drop, name='hla_out')
        self.kir_out = AttentionBlock(1, 32, 64, dropout=r_drop, name='kir_out')
        self.tap_out = AttentionBlock(1, 32, 64, dropout=r_drop, name='tap_out')
        self.mic_out = AttentionBlock(1, 32, 64, dropout=r_drop, name='mic_out')
        self.mut_out = AttentionBlock(1, 32, 64, dropout=r_drop, name='mut_out')
        
        self.hla_proj_h = tf.keras.layers.Dense(128, activation='gelu', name='hla_proj_h')
        self.kir_proj_h = tf.keras.layers.Dense(128, activation='gelu', name='kir_proj_h')
        self.tap_proj_h = tf.keras.layers.Dense(128, activation='gelu', name='tap_proj_h')
        self.mic_proj_h = tf.keras.layers.Dense(128, activation='gelu', name='mic_proj_h')
        self.mut_proj_h = tf.keras.layers.Dense(128, activation='gelu', name='mut_proj_h')
        
        self.hla_proj = tf.keras.layers.Dense(3, activation='softmax', name='hla_proj')
        self.kir_proj = tf.keras.layers.Dense(3, activation='softmax', name='kir_proj')
        self.tap_proj = tf.keras.layers.Dense(3, activation='softmax', name='tap_proj')
        self.mic_proj = tf.keras.layers.Dense(3, activation='softmax', name='mic_proj')
        self.mut_proj = tf.keras.layers.Dense(1, activation='sigmoid', name='mut_proj')

    @tf.function(reduce_retracing=True)
    def call(self, x, s, training=False):
        b_size = tf.shape(x[0])[0]
        
        # Vector Embeddings
        hla_emb = self.hla_emb(x[0])
        kir_emb = self.kir_emb(x[1])
        tap_emb = self.tap_emb(x[2])
        mic_emb = self.mic_emb(x[3])
        gene_emb = self.gene_emb(x[4])
        type_emb = self.type_emb(x[5])
        
        # Segment Embeddings
        hla_emb_s = self.emb_s(s[0])
        kir_emb_s = self.emb_s(s[1])
        tap_emb_s = self.emb_s(s[2])
        mic_emb_s = self.emb_s(s[3])
        gene_emb_s = self.emb_s(s[4])
        
        # Concatenate
        hla_emb_m = self.hla_norm(self.hla_x_proj(tf.concat([hla_emb, hla_emb_s], axis=-1)))
        kir_emb_m = self.kir_norm(self.kir_x_proj(tf.concat([kir_emb, kir_emb_s], axis=-1)))
        tap_emb_m = self.tap_norm(self.tap_x_proj(tf.concat([tap_emb, tap_emb_s], axis=-1)))
        mic_emb_m = self.mic_norm(self.mic_x_proj(tf.concat([mic_emb, mic_emb_s], axis=-1)))
        
        mut_emb = self.mut_norm(self.mut_x_proj(tf.concat([gene_emb, type_emb, gene_emb_s], axis=-1)))
        
        # Merge
        x_in = tf.concat([hla_emb_m, kir_emb_m, tap_emb_m, mic_emb_m, mut_emb], axis=1)
        
        lat = tf.tile(self.lat, (b_size, 1, 1))
        
        lat_att = self.lat_att(lat, x_in, training=training)
        h, h_reg = self.h(lat_att, lat_att, training=training)

        # Decode
        q_hla = tf.tile(self.q_hla, (b_size, 1, 1))
        q_kir = tf.tile(self.q_kir, (b_size, 1, 1))
        q_tap = tf.tile(self.q_tap, (b_size, 1, 1))
        q_mic = tf.tile(self.q_mic, (b_size, 1, 1))
        q_mut = tf.tile(self.q_mut, (b_size, 1, 1))

        hla_out = self.hla_out(q_hla, h)
        kir_out = self.kir_out(q_kir, h)
        tap_out = self.tap_out(q_tap, h)
        mic_out = self.mic_out(q_mic, h)
        mut_out = self.mut_out(q_mut, h)
        
        hla_proj = self.hla_proj(self.hla_proj_h(hla_out))
        kir_proj = self.kir_proj(self.kir_proj_h(kir_out))
        tap_proj = self.tap_proj(self.tap_proj_h(tap_out))
        mic_proj = self.mic_proj(self.mic_proj_h(mic_out))
        mut_proj = self.mut_proj(self.mut_proj_h(mut_out))
        
        reg = h_reg

        return [hla_proj, kir_proj, tap_proj, mic_proj, mut_proj], reg, [h]


def pretrain_adv(df=None, path='/immunome/', keep=True):
    N_EPOCHS=500
    N_BATCH=32

    # Remove controls
    df = df.loc[(df['disease_clean'] != 'Donor') & (df['disease_clean'] != 'HC')].reset_index(drop=True)
    #df = df.loc[df['mut'] != ''].reset_index(drop=True)
    #df = df.loc[df['allele'] != ''].reset_index(drop=True)
    
    # Mutation batch
    m_map = dict({'in-house' : 0,
                  'source2' : 1,
                  '' : 2})
    
    m_map_mask = dict({'in-house' : 0,
                       'source2' : 0,
                       '' : 1})
    
    m_batch = np.eye(3, dtype=np.float32)[(np.asarray([m_map[s] for s in df['mutSource']]).astype(np.int32)),]
    m_batch_int = np.asarray([m_map[s] for s in df['mutSource']])
    m_batch_mask = np.asarray([m_map_mask[s] for s in df['mutSource']])
    
    def cb_weight(x=None, mask=None):
        if mask is not None:
            n = np.sum(x*(1.0-mask), axis=0)
        else:
            n = np.sum(x == 1.0, axis=0)
    
        m_count = np.sum(n)
        beta = (m_count-1)/m_count
        en = (1.0-beta**n)/(1.0-beta)
        freq = en/np.sum(en, axis=-1).reshape([-1, 1])
        
        return freq
    
    batch_freq = cb_weight(m_batch).flatten()
    qq_disc = cce_wq(batch_freq)
    
    # Mutations
    df_mut, mut_t = m_split(df['mut'])
    mut_tag = df['mut']
    df, df_t = c_split(df['allele'])
    
    df['gene'] = df_mut['gene']
    df['type'] = df_mut['type']
    df['tag'] = [s.replace(",", " ") for s in mut_tag]
    
    df_t['gene'] = mut_t['gene']
    df_t['type'] = mut_t['type']
    
    tag_set = {}
    for i in range(df.shape[0]):
        for s in df.iloc[i]['tag'].split(" "):
            tag_set[s] = "Found" 
    
    df_t['tag'] = list(set(tag_set.keys()).difference(set([''])))

    df['batch'] = m_batch_int
    df['batchMask'] = m_batch_mask
    
    # Save Tokens
    pd.DataFrame({'token' : df_t['hla']}).to_csv(f'{path}/hla_token.tsv', sep='\t', index=False)
    pd.DataFrame({'token' : df_t['kir']}).to_csv(f'{path}/kir_token.tsv', sep='\t', index=False)
    pd.DataFrame({'token' : df_t['tap']}).to_csv(f'{path}/tap_token.tsv', sep='\t', index=False)
    pd.DataFrame({'token' : df_t['mic']}).to_csv(f'{path}/mic_token.tsv', sep='\t', index=False)
    pd.DataFrame({'token' : df_t['gene']}).to_csv(f'{path}/gene_token.tsv', sep='\t', index=False)
    pd.DataFrame({'token' : df_t['type']}).to_csv(f'{path}/type_token.tsv', sep='\t', index=False)
    pd.DataFrame({'token' : df_t['tag']}).to_csv(f'{path}/output_token.tsv', sep='\t', index=False)

    train_idx = np.random.choice(np.arange(df.shape[0]), size=int(0.9*df.shape[0]), replace=False)
    test_idx = np.setdiff1d(np.arange(df.shape[0]), train_idx)
    
    df_train = df.iloc[train_idx].reset_index(drop=True)
    df_test = df.iloc[test_idx].reset_index(drop=True)
    
    train_ds = tf.data.Dataset.from_tensor_slices(dict(df_train))
    test_ds = tf.data.Dataset.from_tensor_slices(dict(df_test))
    
    hla_vec = TextProcess(t_dict=df_t['hla'], r_mask=0.15, r_shuff=0.05, r_zero=0.05, seg_id=1, pad=15)
    kir_vec = TextProcess(t_dict=df_t['kir'], r_mask=0.15, r_shuff=0.05, r_zero=0.05, seg_id=2, pad=30)
    tap_vec = TextProcess(t_dict=df_t['tap'], r_mask=0.15, r_shuff=0.05, r_zero=0.05, seg_id=3, pad=6)
    mic_vec = TextProcess(t_dict=df_t['mic'], r_mask=0.15, r_shuff=0.05, r_zero=0.05, seg_id=4, pad=6)
    gene_vec = TextProcess(t_dict=df_t['gene'], r_mask=0.15, r_shuff=0.0, r_zero=0.05, seg_id=5, pad=30, out_depth=len(df_t['gene'])+2)
    type_vec = TextProcess(t_dict=df_t['type'], r_mask=0.15, r_shuff=0.0, r_zero=0.05, seg_id=5, pad=30, out_depth=len(df_t['type'])+2)
    out_vec = tf.keras.layers.TextVectorization(standardize=None, split='whitespace', output_mode='multi_hot', vocabulary=df_t['tag'])
    text_pp = pp_string()


    hla_m = HLAKIR(t_dims=[len(df_t['hla'])+1,
                           len(df_t['kir'])+1,
                           len(df_t['tap'])+1,
                           len(df_t['mic'])+1,
                           len(df_t['gene'])+2,
                           len(df_t['type'])+2,
                           len(df_t['tag'])+1], r_drop=0.1)
    
    disc_m = AEDiscriminatorX(out_dim=3, h_dims=[512, 128])
    
    gen_opt = tf.keras.optimizers.Adam(learning_rate=LRSchedule(target_lr=1e-4, warm_step=1000), weight_decay=0.001)
    disc_opt = tf.keras.optimizers.Adam(learning_rate=LRSchedule(target_lr=1e-4, warm_step=1000), beta_1=0.5, beta_2=0.9, weight_decay=0.0001)

    
    # Calculate weights
    vec_hla, hla_w, hla_s, hla_count = hla_vec(text_pp(df_train['hla']))
    vec_kir, kir_w, kir_s, kir_count = kir_vec(text_pp(df_train['kir']))
    vec_tap, tap_w, tap_s, tap_count = tap_vec(text_pp(df_train['tap']))
    vec_mic, mic_w, mic_s, mic_count = mic_vec(text_pp(df_train['mic']))
    vec_gene, gene_w, gene_s, gene_count = gene_vec(text_pp(df_train['gene']), multi_hot=True)
    vec_type, type_w, type_s, type_count = type_vec(text_pp(df_train['type']), multi_hot=True)
    
    hla_weight = tf.reshape(tf.cast(tf.greater(tf.reduce_sum(hla_s, axis=-1), 0), tf.float32), [-1, 1])
    kir_weight = tf.reshape(tf.cast(tf.greater(tf.reduce_sum(kir_s, axis=-1), 0), tf.float32), [-1, 1])
    tap_weight = tf.reshape(tf.cast(tf.greater(tf.reduce_sum(tap_s, axis=-1), 0), tf.float32), [-1, 1])
    mic_weight = tf.reshape(tf.cast(tf.greater(tf.reduce_sum(mic_s, axis=-1), 0), tf.float32), [-1, 1])
    
    
    weight_w = []
    for item, vals in zip([hla_count, kir_count, tap_count, mic_count], [hla_weight, kir_weight, tap_weight, mic_weight]):
        
        local_c = (1.0 + tf.reduce_sum(item*tf.expand_dims(vals, axis=1), axis=0))
        weight_w.append(tf.math.sqrt(1.0/(local_c / tf.reduce_sum(local_c, axis=-1, keepdims=True))))


    hla_b_weight = weight_w[0]
    kir_b_weight = weight_w[1]
    tap_b_weight = weight_w[2]
    mic_b_weight = weight_w[3]
    
    def train_step(x, y, w, s, b, b_mask):
        confusion_target = tf.expand_dims(tf.constant([0.5, 0.5], dtype=tf.float32), axis=0)
        local_w = 1.0-tf.squeeze(b_mask)
    
        with tf.GradientTape() as gen_tape, tf.GradientTape() as disc_tape:
            allele_out, reg, emb = hla_m(x, s, training=True)
            disc_out, disc_out_logit = disc_m(tf.reshape(emb[0], [-1, 32*256]), training=True)
            
            disc_loss = tf.math.reduce_mean(qq_disc(b, disc_out))
            gen_loss = tf.math.reduce_sum(local_w*kl_dist(tf.nn.softmax(disc_out_logit[:, 0:2], axis=-1), confusion_target))/tf.math.maximum(tf.math.reduce_sum(local_w), 1.0)
            
            loss_hla = cce_w_allele(y[0], allele_out[0], w[0], hla_b_weight)
            loss_kir = cce_w_allele(y[1], allele_out[1], w[1], kir_b_weight)
            loss_tap = cce_w_allele(y[2], allele_out[2], w[2], tap_b_weight)
            loss_mic = cce_w_allele(y[3], allele_out[3], w[3], mic_b_weight)
            loss_mut = cce_w(y[4], tf.squeeze(allele_out[4], axis=-1), w[4])
            
            loss = loss_hla  + loss_kir + loss_tap + loss_mic + loss_mut + reg + gen_loss
        
        # Gradients
        grad = gen_tape.gradient(loss, hla_m.trainable_variables)
        gen_opt.apply_gradients(zip(grad, hla_m.trainable_variables))
        
        disc_grad = disc_tape.gradient(disc_loss, disc_m.trainable_variables)
        disc_opt.apply_gradients(zip(disc_grad, disc_m.trainable_variables))
    
        return [loss_hla, loss_kir, loss_tap, loss_mic, loss_mut], [reg, disc_loss, gen_loss]
    
    def test_step(x, y, w, s, b, b_mask):
    
        # One hot encode
        confusion_target = tf.expand_dims(tf.constant([0.5, 0.5], dtype=tf.float32), axis=0)
        local_w = 1.0-tf.squeeze(b_mask)
        
        allele_out, reg, emb = hla_m(x, s, training=False)
        disc_out, disc_out_logit = disc_m(tf.reshape(emb[0], [-1, 32*256]), training=True)
        
        disc_loss = tf.math.reduce_mean(qq_disc(b, disc_out))
        gen_loss = tf.math.reduce_sum(local_w*kl_dist(tf.nn.softmax(disc_out_logit[:, 0:2], axis=-1), confusion_target))/tf.math.maximum(tf.math.reduce_sum(local_w), 1.0)
        
        loss_hla = cce_w_allele(y[0], allele_out[0], w[0], hla_b_weight)
        loss_kir = cce_w_allele(y[1], allele_out[1], w[1], kir_b_weight)
        loss_tap = cce_w_allele(y[2], allele_out[2], w[2], tap_b_weight)
        loss_mic = cce_w_allele(y[3], allele_out[3], w[3], mic_b_weight)
        loss_mut = cce_w(y[4], tf.squeeze(allele_out[4], axis=-1), w[4])

    
        return [loss_hla, loss_kir, loss_tap, loss_mic, loss_mut], [reg, disc_loss, gen_loss]
    
    # Train
    train_ds = train_ds.batch(N_BATCH).prefetch(tf.data.AUTOTUNE)
    test_ds = test_ds.batch(N_BATCH).prefetch(tf.data.AUTOTUNE)
    
    for epoch in range(N_EPOCHS):
        for elem in iter(train_ds):
            vec_hla, hla_w, hla_s, hla_count = hla_vec(text_pp(elem['hla'].numpy().astype("str")))
            vec_kir, kir_w, kir_s, kir_count = kir_vec(text_pp(elem['kir'].numpy().astype("str")))
            vec_tap, tap_w, tap_s, tap_count = tap_vec(text_pp(elem['tap'].numpy().astype("str")))
            vec_mic, mic_w, mic_s, mic_count = mic_vec(text_pp(elem['mic'].numpy().astype("str")))
            vec_gene, gene_w, gene_s, gene_count = gene_vec(text_pp(elem['gene'].numpy().astype("str")), multi_hot=True)
            vec_type, type_w, type_s, type_count = type_vec(text_pp(elem['type'].numpy().astype("str")), multi_hot=True)
            
            vec_out = out_vec(elem['tag'])
            vec_w = tf.reshape(tf.cast(tf.math.greater(tf.reduce_sum(vec_out, axis=-1), 0.0), tf.float32), [-1, 1])
            
            # Modify weights
            hla_weight = tf.reshape(tf.cast(tf.greater(tf.reduce_sum(hla_s, axis=-1), 0), tf.float32), [-1, 1])
            kir_weight = tf.reshape(tf.cast(tf.greater(tf.reduce_sum(kir_s, axis=-1), 0), tf.float32), [-1, 1])
            tap_weight = tf.reshape(tf.cast(tf.greater(tf.reduce_sum(tap_s, axis=-1), 0), tf.float32), [-1, 1])
            mic_weight = tf.reshape(tf.cast(tf.greater(tf.reduce_sum(mic_s, axis=-1), 0), tf.float32), [-1, 1])
            
            vec_hla_m, hla_w_m, hla_w_m_s, _ = hla_vec(text_pp(elem['hla'].numpy().astype("str")), training=True)
            vec_kir_m, kir_w_m, kir_w_m_s, _ = kir_vec(text_pp(elem['kir'].numpy().astype("str")), training=True)
            vec_tap_m, tap_w_m, tap_w_m_s, _ = tap_vec(text_pp(elem['tap'].numpy().astype("str")), training=True)
            vec_mic_m, mic_w_m, mic_w_m_s, _ = mic_vec(text_pp(elem['mic'].numpy().astype("str")), training=True)
            vec_gene_m, gene_w_m, gene_w_m_s, _ = gene_vec(text_pp(elem['gene'].numpy().astype("str")), multi_hot=True, training=True)
            vec_type_m, type_w_m, type_w_m_s, _ = type_vec(text_pp(elem['type'].numpy().astype("str")), multi_hot=True, training=True)
            
            # One-hot
            b_mat = tf.one_hot(elem['batch'], depth=3)
            b_mask = tf.cast(tf.reshape(elem['batchMask'], [-1, 1]), tf.float32)
            
            loss, reg = train_step(x=[vec_hla_m, vec_kir_m, vec_tap_m, vec_mic_m, vec_gene_m, vec_type_m],
                                   y=[hla_count, kir_count, tap_count, mic_count, vec_out],
                                   w=[hla_weight, kir_weight, tap_weight, mic_weight, vec_w],
                                   s=[hla_s, kir_s, tap_s, mic_s, gene_s, type_s],
                                   b=b_mat,
                                   b_mask=b_mask)
            
            print(f"\rEpoch {epoch} HLA Loss: {loss[0]:.3f}, KIR Loss: {loss[1]:.3f}, TAP Loss: {loss[2]:.3f}, MIC Loss: {loss[3]:.3f}, Mut Loss: {loss[4]:.3f} Reg Loss: {reg[0]:.3f} Disc Loss: {reg[1]:.3f} Gen Loss: {reg[2]:.3f}", end='', flush=True)
        
        
        hla_val_loss = []
        kir_val_loss = []
        tap_val_loss = []
        mic_val_loss = []
        mut_val_loss = []
        gen_val_loss = []
        
        for elem in iter(test_ds):
            vec_hla, hla_w, hla_s, hla_count = hla_vec(text_pp(elem['hla'].numpy().astype("str")))
            vec_kir, kir_w, kir_s, kir_count = kir_vec(text_pp(elem['kir'].numpy().astype("str")))
            vec_tap, tap_w, tap_s, tap_count = tap_vec(text_pp(elem['tap'].numpy().astype("str")))
            vec_mic, mic_w, mic_s, mic_count = mic_vec(text_pp(elem['mic'].numpy().astype("str")))
            vec_gene, gene_w, gene_s, gene_count = gene_vec(text_pp(elem['gene'].numpy().astype("str")), multi_hot=True)
            vec_type, type_w, type_s, type_count = type_vec(text_pp(elem['type'].numpy().astype("str")), multi_hot=True)
            
            vec_out = out_vec(elem['tag'])
            vec_w = tf.reshape(tf.cast(tf.math.greater(tf.reduce_sum(vec_out, axis=-1), 0.0), tf.float32), [-1, 1])

            # Modify weights
            hla_weight = tf.reshape(tf.cast(tf.greater(tf.reduce_sum(hla_s, axis=-1), 0), tf.float32), [-1, 1])
            kir_weight = tf.reshape(tf.cast(tf.greater(tf.reduce_sum(kir_s, axis=-1), 0), tf.float32), [-1, 1])
            tap_weight = tf.reshape(tf.cast(tf.greater(tf.reduce_sum(tap_s, axis=-1), 0), tf.float32), [-1, 1])
            mic_weight = tf.reshape(tf.cast(tf.greater(tf.reduce_sum(mic_s, axis=-1), 0), tf.float32), [-1, 1])
            
            # One-hot
            b_mat = tf.one_hot(elem['batch'], depth=3)
            b_mask = tf.cast(tf.reshape(elem['batchMask'], [-1, 1]), tf.float32)

            loss, reg = test_step(x=[vec_hla, vec_kir, vec_tap, vec_mic, vec_gene, vec_type],
                                  y=[hla_count, kir_count, tap_count, mic_count, vec_out],
                                  w=[hla_weight, kir_weight, tap_weight, mic_weight, vec_w],
                                  s=[hla_s, kir_s, tap_s, mic_s, gene_s, type_s], 
                                  b=b_mat,
                                  b_mask=b_mask)

            hla_val_loss.append(loss[0])
            kir_val_loss.append(loss[1])
            tap_val_loss.append(loss[2])
            mic_val_loss.append(loss[3])
            mut_val_loss.append(loss[4])
            gen_val_loss.append(reg[2])
        
        hla_val_loss = np.mean(np.asarray(hla_val_loss))
        kir_val_loss = np.mean(np.asarray(kir_val_loss))
        tap_val_loss = np.mean(np.asarray(tap_val_loss))
        mic_val_loss = np.mean(np.asarray(mic_val_loss))
        mut_val_loss = np.mean(np.asarray(mut_val_loss))
        gen_val_loss = np.mean(np.asarray(gen_val_loss))
        
        print(f" Validation HLA Loss: {hla_val_loss:.3f}, KIR Loss: {kir_val_loss:.3f}, TAP Loss: {tap_val_loss:.3f}, MIC Loss: {mic_val_loss:.3f} Mut Loss: {mut_val_loss:.3f}  Gen Loss: {gen_val_loss:.3f}")
        
    if keep:
        hla_m.save_weights('{}/immunome_model.weights.h5'.format(path))
        hla_m.save('{}/immunome_model/2/'.format(path))


def pretrain(df=None, path='/Research/immunome/', keep=True):
    N_EPOCHS=150
    N_BATCH=48

    # Remove controls
    df = df.loc[[bool(re.search(r'KIR', s)) for s in df['allele']]].reset_index(drop=True)
    df = df.loc[(df['disease_clean'] != 'Donor') & (df['disease_clean'] != 'HC')].reset_index(drop=True)
    df = df.sample(frac=1.0, replace=False).reset_index(drop=True)
    
    # Mutation batch
    m_map = dict({'in-house' : 0,
                  'MLL' : 1,
                  '' : 2})
    
    m_map_mask = dict({'in-house' : 0,
                       'MLL' : 0,
                       '' : 1})
    
    m_batch = np.eye(3, dtype=np.float32)[(np.asarray([m_map[s] for s in df['mutSource']]).astype(np.int32)),]
    m_batch_int = np.asarray([m_map[s] for s in df['mutSource']])
    m_batch_mask = np.asarray([m_map_mask[s] for s in df['mutSource']])
    
    def cb_weight(x=None, mask=None):
        if mask is not None:
            n = np.sum(x*(1.0-mask), axis=0)
        else:
            n = np.sum(x == 1.0, axis=0)
    
        m_count = np.sum(n)
        beta = (m_count-1)/m_count
        en = (1.0-beta**n)/(1.0-beta)
        freq = en/np.sum(en, axis=-1).reshape([-1, 1])
        
        return freq
    
    batch_freq = cb_weight(m_batch).flatten()
    qq_disc = cce_wq(batch_freq)
    
    # Mutations
    df_mut, mut_t = m_split(df['mut'])
    mut_tag = df['mut']
    df, df_t = c_split(df['allele'])
    
    df['gene'] = df_mut['gene']
    df['type'] = df_mut['type']
    df['tag'] = [s.replace(",", " ") for s in mut_tag]
    
    df_t['gene'] = mut_t['gene']
    df_t['type'] = mut_t['type']
    
    tag_set = {}
    for i in range(df.shape[0]):
        for s in df.iloc[i]['tag'].split(" "):
            tag_set[s] = "Found" 
    
    df_t['tag'] = list(set(tag_set.keys()).difference(set([''])))

    df['batch'] = m_batch_int
    df['batchMask'] = m_batch_mask
    
    # Save Tokens
    pd.DataFrame({'token' : df_t['hla']}).to_csv(f'{path}/hla_token.tsv', sep='\t', index=False)
    pd.DataFrame({'token' : df_t['kir']}).to_csv(f'{path}/kir_token.tsv', sep='\t', index=False)
    pd.DataFrame({'token' : df_t['tap']}).to_csv(f'{path}/tap_token.tsv', sep='\t', index=False)
    pd.DataFrame({'token' : df_t['mic']}).to_csv(f'{path}/mic_token.tsv', sep='\t', index=False)
    pd.DataFrame({'token' : df_t['gene']}).to_csv(f'{path}/gene_token.tsv', sep='\t', index=False)
    pd.DataFrame({'token' : df_t['type']}).to_csv(f'{path}/type_token.tsv', sep='\t', index=False)
    pd.DataFrame({'token' : df_t['tag']}).to_csv(f'{path}/output_token.tsv', sep='\t', index=False)

    train_idx = np.random.choice(np.arange(df.shape[0]), size=int(0.9*df.shape[0]), replace=False)
    test_idx = np.setdiff1d(np.arange(df.shape[0]), train_idx)
    
    df_train = df.iloc[train_idx].reset_index(drop=True)
    df_test = df.iloc[test_idx].reset_index(drop=True)
    
    train_ds = tf.data.Dataset.from_tensor_slices(dict(df_train))
    test_ds = tf.data.Dataset.from_tensor_slices(dict(df_test))
    
    hla_vec = TextProcess(t_dict=df_t['hla'], r_mask=0.05, r_shuff=0.01, r_zero=0.01, seg_id=1, pad=15)
    kir_vec = TextProcess(t_dict=df_t['kir'], r_mask=0.05, r_shuff=0.01, r_zero=0.01, seg_id=2, pad=30)
    tap_vec = TextProcess(t_dict=df_t['tap'], r_mask=0.05, r_shuff=0.01, r_zero=0.01, seg_id=3, pad=6)
    mic_vec = TextProcess(t_dict=df_t['mic'], r_mask=0.05, r_shuff=0.01, r_zero=0.01, seg_id=4, pad=6)
    gene_vec = TextProcess(t_dict=df_t['gene'], r_mask=0.05, r_shuff=0.0, r_zero=0.01, seg_id=5, pad=30, out_depth=len(df_t['gene'])+2)
    type_vec = TextProcess(t_dict=df_t['type'], r_mask=0.05, r_shuff=0.0, r_zero=0.01, seg_id=5, pad=30, out_depth=len(df_t['type'])+2)
    out_vec = tf.keras.layers.TextVectorization(standardize=None, split='whitespace', output_mode='multi_hot', vocabulary=df_t['tag'])
    text_pp = pp_string()


    hla_m = HLAKIRCont(t_dims=[len(df_t['hla'])+1,
                               len(df_t['kir'])+1,
                               len(df_t['tap'])+1,
                               len(df_t['mic'])+1,
                               len(df_t['gene'])+2,
                               len(df_t['type'])+2,
                               len(df_t['tag'])+1], r_drop=0.1)
    
    
    gen_opt = tf.keras.optimizers.Adam(learning_rate=LRSchedule(target_lr=1e-4, warm_step=10000), weight_decay=0.001)
    
    # Calculate weights
    vec_hla, hla_w, hla_s, hla_count = hla_vec(text_pp(df_train['hla']))
    vec_kir, kir_w, kir_s, kir_count = kir_vec(text_pp(df_train['kir']))
    vec_tap, tap_w, tap_s, tap_count = tap_vec(text_pp(df_train['tap']))
    vec_mic, mic_w, mic_s, mic_count = mic_vec(text_pp(df_train['mic']))
    vec_gene, gene_w, gene_s, gene_count = gene_vec(text_pp(df_train['gene']), multi_hot=True)
    vec_type, type_w, type_s, type_count = type_vec(text_pp(df_train['type']), multi_hot=True)
    
    hla_weight = tf.reshape(tf.cast(tf.greater(tf.reduce_sum(hla_s, axis=-1), 0), tf.float32), [-1, 1])
    kir_weight = tf.reshape(tf.cast(tf.greater(tf.reduce_sum(kir_s, axis=-1), 0), tf.float32), [-1, 1])
    tap_weight = tf.reshape(tf.cast(tf.greater(tf.reduce_sum(tap_s, axis=-1), 0), tf.float32), [-1, 1])
    mic_weight = tf.reshape(tf.cast(tf.greater(tf.reduce_sum(mic_s, axis=-1), 0), tf.float32), [-1, 1])
    
    
    weight_w = []
    for item, vals in zip([hla_count, kir_count, tap_count, mic_count], [hla_weight, kir_weight, tap_weight, mic_weight]):
        
        local_c = (1.0 + tf.reduce_sum(item*tf.expand_dims(vals, axis=1), axis=0))
        weight_w.append(tf.math.sqrt(1.0/(local_c / tf.reduce_sum(local_c, axis=-1, keepdims=True))))


    hla_b_weight = weight_w[0]
    kir_b_weight = weight_w[1]
    tap_b_weight = weight_w[2]
    mic_b_weight = weight_w[3]
    
    def train_step(x, y, w, s, b, b_mask):
        confusion_target = tf.expand_dims(tf.constant([0.5, 0.5], dtype=tf.float32), axis=0)
        local_w = 1.0-tf.squeeze(b_mask)
    
        with tf.GradientTape() as gen_tape:
            allele_out, reg, emb = hla_m(x, s, training=True)
            
            loss_hla = cce_w_allele(y[0], allele_out[0], w[0], hla_b_weight)
            loss_kir = cce_w_allele(y[1], allele_out[1], w[1], kir_b_weight)
            loss_tap = cce_w_allele(y[2], allele_out[2], w[2], tap_b_weight)
            loss_mic = cce_w_allele(y[3], allele_out[3], w[3], mic_b_weight)
            loss_mut = cce_w(y[4], tf.squeeze(allele_out[4], axis=-1), w[4])
            
            loss = loss_hla  + loss_kir + loss_tap + loss_mic + loss_mut + reg
        
        # Gradients
        grad = gen_tape.gradient(loss, hla_m.trainable_variables)
        gen_opt.apply_gradients(zip(grad, hla_m.trainable_variables))
        
        return [loss_hla, loss_kir, loss_tap, loss_mic, loss_mut], [reg, 0.0, 0.0]
    
    def test_step(x, y, w, s, b, b_mask):
    
        # One hot encode
        confusion_target = tf.expand_dims(tf.constant([0.5, 0.5], dtype=tf.float32), axis=0)
        local_w = 1.0-tf.squeeze(b_mask)
        
        allele_out, reg, emb = hla_m(x, s, training=False)
        
        loss_hla = cce_w_allele(y[0], allele_out[0], w[0], hla_b_weight)
        loss_kir = cce_w_allele(y[1], allele_out[1], w[1], kir_b_weight)
        loss_tap = cce_w_allele(y[2], allele_out[2], w[2], tap_b_weight)
        loss_mic = cce_w_allele(y[3], allele_out[3], w[3], mic_b_weight)
        loss_mut = cce_w(y[4], tf.squeeze(allele_out[4], axis=-1), w[4])

    
        return [loss_hla, loss_kir, loss_tap, loss_mic, loss_mut], [reg, 0.0, 0.0]
    
    # Train
    train_ds = train_ds.batch(N_BATCH).prefetch(tf.data.AUTOTUNE)
    test_ds = test_ds.batch(N_BATCH).prefetch(tf.data.AUTOTUNE)
    
    for epoch in range(N_EPOCHS):
        for elem in iter(train_ds):
            vec_hla, hla_w, hla_s, hla_count = hla_vec(text_pp(elem['hla'].numpy().astype("str")))
            vec_kir, kir_w, kir_s, kir_count = kir_vec(text_pp(elem['kir'].numpy().astype("str")))
            vec_tap, tap_w, tap_s, tap_count = tap_vec(text_pp(elem['tap'].numpy().astype("str")))
            vec_mic, mic_w, mic_s, mic_count = mic_vec(text_pp(elem['mic'].numpy().astype("str")))
            vec_gene, gene_w, gene_s, gene_count = gene_vec(text_pp(elem['gene'].numpy().astype("str")), multi_hot=True)
            vec_type, type_w, type_s, type_count = type_vec(text_pp(elem['type'].numpy().astype("str")), multi_hot=True)
            
            vec_out = out_vec(elem['tag'])
            vec_w = tf.reshape(tf.cast(tf.math.greater(tf.reduce_sum(vec_out, axis=-1), 0.0), tf.float32), [-1, 1])
            
            # Modify weights
            hla_weight = tf.reshape(tf.cast(tf.greater(tf.reduce_sum(hla_s, axis=-1), 0), tf.float32), [-1, 1])
            kir_weight = tf.reshape(tf.cast(tf.greater(tf.reduce_sum(kir_s, axis=-1), 0), tf.float32), [-1, 1])
            tap_weight = tf.reshape(tf.cast(tf.greater(tf.reduce_sum(tap_s, axis=-1), 0), tf.float32), [-1, 1])
            mic_weight = tf.reshape(tf.cast(tf.greater(tf.reduce_sum(mic_s, axis=-1), 0), tf.float32), [-1, 1])
            
            vec_hla_m, hla_w_m, hla_w_m_s, _ = hla_vec(text_pp(elem['hla'].numpy().astype("str")), training=True)
            vec_kir_m, kir_w_m, kir_w_m_s, _ = kir_vec(text_pp(elem['kir'].numpy().astype("str")), training=True)
            vec_tap_m, tap_w_m, tap_w_m_s, _ = tap_vec(text_pp(elem['tap'].numpy().astype("str")), training=True)
            vec_mic_m, mic_w_m, mic_w_m_s, _ = mic_vec(text_pp(elem['mic'].numpy().astype("str")), training=True)
            vec_gene_m, gene_w_m, gene_w_m_s, _ = gene_vec(text_pp(elem['gene'].numpy().astype("str")), multi_hot=True, training=True)
            vec_type_m, type_w_m, type_w_m_s, _ = type_vec(text_pp(elem['type'].numpy().astype("str")), multi_hot=True, training=True)
            
            # One-hot
            b_mat = tf.one_hot(elem['batch'], depth=3)
            b_mask = tf.cast(tf.reshape(elem['batchMask'], [-1, 1]), tf.float32)
            
            loss, reg = train_step(x=[vec_hla_m, vec_kir_m, vec_tap_m, vec_mic_m, vec_gene_m, vec_type_m],
                                   y=[hla_count, kir_count, tap_count, mic_count, vec_out],
                                   w=[hla_weight, kir_weight, tap_weight, mic_weight, vec_w],
                                   s=[hla_s, kir_s, tap_s, mic_s, gene_s, type_s],
                                   b=b_mat,
                                   b_mask=b_mask)
            
            print(f"\rEpoch {epoch} HLA Loss: {loss[0]:.3f}, KIR Loss: {loss[1]:.3f}, TAP Loss: {loss[2]:.3f}, MIC Loss: {loss[3]:.3f}, Mut Loss: {loss[4]:.3f} Reg Loss: {reg[0]:.3f} Disc Loss: {reg[1]:.3f} Gen Loss: {reg[1]:.3f}", end='', flush=True)
        
        
        hla_val_loss = []
        kir_val_loss = []
        tap_val_loss = []
        mic_val_loss = []
        mut_val_loss = []
        gen_val_loss = []
        
        for elem in iter(test_ds):
            vec_hla, hla_w, hla_s, hla_count = hla_vec(text_pp(elem['hla'].numpy().astype("str")))
            vec_kir, kir_w, kir_s, kir_count = kir_vec(text_pp(elem['kir'].numpy().astype("str")))
            vec_tap, tap_w, tap_s, tap_count = tap_vec(text_pp(elem['tap'].numpy().astype("str")))
            vec_mic, mic_w, mic_s, mic_count = mic_vec(text_pp(elem['mic'].numpy().astype("str")))
            vec_gene, gene_w, gene_s, gene_count = gene_vec(text_pp(elem['gene'].numpy().astype("str")), multi_hot=True)
            vec_type, type_w, type_s, type_count = type_vec(text_pp(elem['type'].numpy().astype("str")), multi_hot=True)
            
            vec_out = out_vec(elem['tag'])
            vec_w = tf.reshape(tf.cast(tf.math.greater(tf.reduce_sum(vec_out, axis=-1), 0.0), tf.float32), [-1, 1])

            # Modify weights
            hla_weight = tf.reshape(tf.cast(tf.greater(tf.reduce_sum(hla_s, axis=-1), 0), tf.float32), [-1, 1])
            kir_weight = tf.reshape(tf.cast(tf.greater(tf.reduce_sum(kir_s, axis=-1), 0), tf.float32), [-1, 1])
            tap_weight = tf.reshape(tf.cast(tf.greater(tf.reduce_sum(tap_s, axis=-1), 0), tf.float32), [-1, 1])
            mic_weight = tf.reshape(tf.cast(tf.greater(tf.reduce_sum(mic_s, axis=-1), 0), tf.float32), [-1, 1])
            
            # One-hot
            b_mat = tf.one_hot(elem['batch'], depth=3)
            b_mask = tf.cast(tf.reshape(elem['batchMask'], [-1, 1]), tf.float32)

            loss, reg = test_step(x=[vec_hla, vec_kir, vec_tap, vec_mic, vec_gene, vec_type],
                                  y=[hla_count, kir_count, tap_count, mic_count, vec_out],
                                  w=[hla_weight, kir_weight, tap_weight, mic_weight, vec_w],
                                  s=[hla_s, kir_s, tap_s, mic_s, gene_s, type_s], 
                                  b=b_mat,
                                  b_mask=b_mask)

            hla_val_loss.append(loss[0])
            kir_val_loss.append(loss[1])
            tap_val_loss.append(loss[2])
            mic_val_loss.append(loss[3])
            mut_val_loss.append(loss[4])
            gen_val_loss.append(reg[1])
        
        hla_val_loss = np.mean(np.asarray(hla_val_loss))
        kir_val_loss = np.mean(np.asarray(kir_val_loss))
        tap_val_loss = np.mean(np.asarray(tap_val_loss))
        mic_val_loss = np.mean(np.asarray(mic_val_loss))
        mut_val_loss = np.mean(np.asarray(mut_val_loss))
        gen_val_loss = np.mean(np.asarray(gen_val_loss))
        
        print(f" Validation HLA Loss: {hla_val_loss:.3f}, KIR Loss: {kir_val_loss:.3f}, TAP Loss: {tap_val_loss:.3f}, MIC Loss: {mic_val_loss:.3f} Mut Loss: {mut_val_loss:.3f}  Gen Loss: {gen_val_loss:.3f}")
        
    if keep:
        hla_m.save_weights('{}/immunome_model.weights.h5'.format(path))
        hla_m.save('{}/immunome_model/1/'.format(path))


if __name__ == "__main__":
    
    
    path = '/Research/immunome/'
    allele_ft = pd.read_csv(f'{path}/sample_data.tsv', sep='\t').fillna("")
    
    pretrain(allele_ft)


