import unittest
import jax
import jax.numpy as jnp
import numpy as np
from ios.cadence_repair_loss import supervised_adapter_loss


class CadenceLossTests(unittest.TestCase):
  def heads(self):return {'slot':jnp.zeros((1,4)),'delay':jnp.zeros((1,21)),'joint':jnp.zeros((1,4,32,18))}

  def test_censored_wait_trains_timing_not_fictional_slot_or_xy(self):
    h=self.heads()
    grad=jax.grad(supervised_adapter_loss)(h,jnp.array([[2,10,10,20]]),jnp.array([True]))
    np.testing.assert_array_equal(grad['slot'],0)
    np.testing.assert_array_equal(grad['joint'],0)
    self.assertGreater(float(jnp.linalg.norm(grad['delay'])),0)

  def test_unknown_slot_does_not_train_position_even_if_position_mask_is_bad(self):
    grad=jax.grad(supervised_adapter_loss)(self.heads(),jnp.array([[-1,10,10,1]]),jnp.array([True]))
    np.testing.assert_array_equal(grad['slot'],0)
    np.testing.assert_array_equal(grad['joint'],0)

  def test_wrong_high_confidence_wait_has_finite_nonzero_timing_gradient(self):
    h=self.heads();h['delay']=h['delay'].at[0,19].set(1000)
    grad=jax.grad(supervised_adapter_loss)(h,jnp.array([[1,10,10,0]]),jnp.array([True]))
    self.assertTrue(bool(jnp.all(jnp.isfinite(grad['delay']))))
    self.assertGreater(abs(float(grad['delay'][0,19])),0)


if __name__=='__main__':unittest.main()
