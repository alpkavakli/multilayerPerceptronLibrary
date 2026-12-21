createTensor(...)
freeTensor(...)
getTensorElement(...)
setTensorElement(...)
flattenTensor(...)
reshapeTensor(...)
matrixMultiply(...)


Also, I have to give each layer a tensor. The thing I defined as a tensor is a ragged tensor, each row has different amount of elements.

Implement with double linked list

# MLP — Backpropagation TODO

## 1. Correctness Checks (Before Training)

- [ ] Verify all weight, bias and delta indexing.
- [ ] Use currentLayersDeltas[curNeuronIndex] instead of
      outputDeltas[postIndex] for hidden weight gradients.
- [ ] Verify that weights and weight gradients do not
      share the same memory address.
- [ ] Ensure input values are stored in the input
      layer's post-activation array.
- [ ] Verify loss derivative signs and normalization.
- [ ] Return the calculated loss from calculateGradients().
- [ ] Free all dynamically allocated delta arrays.
- [ ] Check memory allocation failures.
- [ ] Perform numerical gradient checking.
- [ ] Test with different layer sizes (e.g. 2-4-6-2).

## 2. Code Readability

- [ ] Standardize layer and neuron naming conventions.
- [ ] Remove unused and duplicate variables.
- [ ] Declare variables in the smallest necessary scope.
- [ ] Move loop-invariant declarations outside loops.
- [ ] Remove redundant and outdated comments.
- [ ] Separate output delta, hidden delta and gradient
      calculations into reusable functions.
- [ ] Unify output and hidden weight gradient calculations.

## 3. Computational Optimization (After Working Release)

- [ ] Reverse hidden delta loop order to enable sequential
      access to contiguous weight arrays.
- [ ] Separate weighted delta sums from activation
      derivative calculations.
- [ ] Cache layer-specific pointers outside neuron loops.
- [ ] Cache row pointers instead of repeatedly calculating
      flat weight indices.
- [ ] Cache frequently reused delta values.
- [ ] Reduce unnecessary pointer dereferencing.
- [ ] Investigate function pointer call overhead.
- [ ] Enable compiler optimizations.
- [ ] Investigate SIMD vectorization (AVX2, AVX-512).
- [ ] Investigate OpenMP multithreading.
- [ ] Investigate cache blocking for large matrices.

## 4. Memory Optimization

- [ ] Preallocate delta arrays during model initialization.
- [ ] Avoid malloc/free calls during backpropagation.
- [ ] Consider adding a deltaTensor to model_t.
- [ ] Investigate using two reusable delta buffers instead
      of storing every layer's deltas.
- [ ] Investigate contiguous allocation of all model weights
      in a single memory block.
- [ ] Consider aligned memory allocation for SIMD.
- [ ] Check for memory leaks.

## 5. Optimizers

- [ ] SGD
- [ ] Momentum
- [ ] Nesterov Momentum
- [ ] AdaGrad
- [ ] RMSProp
- [ ] Adam
- [ ] AdamW

## 6. Training Infrastructure

- [ ] Training loop
- [ ] Epoch management
- [ ] Gradient accumulation
- [ ] Mini-batch training
- [ ] Learning rate scheduling
- [ ] Loss tracking
- [ ] Model serialization (save/load)
- [ ] XOR learning test
- [ ] Regression test
- [ ] Classification test

## 7. Benchmarking

- [ ] Establish a baseline before optimization.
- [ ] Measure forward propagation time.
- [ ] Measure backward propagation time.
- [ ] Measure optimizer execution time.
- [ ] Compare sequential and strided memory access.
- [ ] Compare allocation strategies.
- [ ] Benchmark different model and batch sizes.
- [ ] Verify numerical correctness after each optimization.