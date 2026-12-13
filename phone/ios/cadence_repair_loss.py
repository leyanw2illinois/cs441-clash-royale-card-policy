"""Masked supervised losses; unknown actions never become guessed targets."""
import jax
import jax.numpy as jnp
import optax


def supervised_adapter_loss(outputs,targets,position_mask):
  def mean_masked(values,flags):
    return (values*flags).sum()/jnp.maximum(flags.sum(),1)
  delay=optax.softmax_cross_entropy_with_integer_labels(outputs['delay'],targets[:,3]).mean()
  denominator=jax.scipy.special.logsumexp(outputs['delay'],axis=-1)
  log_near=jax.scipy.special.logsumexp(outputs['delay'][:,:3],axis=-1)-denominator
  log_later=jax.scipy.special.logsumexp(outputs['delay'][:,3:],axis=-1)-denominator
  near=(targets[:,3]<=2).astype(jnp.float32)
  timing=-(near*log_near+(1-near)*log_later).mean()
  active=(targets[:,3]<20)&(targets[:,0]>=0)
  slot=mean_masked(optax.softmax_cross_entropy_with_integer_labels(outputs['slot'],jnp.maximum(targets[:,0],0)),active)
  joint=outputs['joint'][jnp.arange(targets.shape[0]),jnp.maximum(targets[:,0],0)].reshape(-1,576)
  position=mean_masked(optax.softmax_cross_entropy_with_integer_labels(joint,targets[:,1]*18+targets[:,2]),active&position_mask)
  return delay+timing+slot+position
