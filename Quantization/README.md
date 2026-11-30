## **MODEL Quantization** - 
- **Quantization** means conversion from higher memory format to a lower memory format.
- Given a NN we have some weights in a matrix in one of the NN layers, the weights would be in 32 bits or FP32.
- say one wieght's value is 0.72 in terms of 32 bits.
- to avoid excessive compute resource consumption, these weights can be converted to int 8 bits format, afterwhich inferencing will use less compute locally.
- Can be converted to FP16 bits also
- FP - floating point numbers - these have a sign exponent and a mantissa(fraction)
- Full precision means in case of a **FP32 weight's value => 1bit is the sign 8 bits are the exponent and 23 bits are the mantissa which means the fraction or decimal, it will have 7 decimal digits of precision.
say a model's some weight is 0.123456789 a FP32 will store it upto 0.12345679 (rounding off the last), its still called full precision
- **FP16 (Half Precision)**
FP16 = 16 bit floating point here 1 bit is the sign and 5 bits are the exponent and 10 bits are the mantissa(fraction), which means upto 3-4 decimal points of precision as it will be 2bytes per number, say a model's weight => 0.123456789 then it will be 0.1235 losing some accuracy
---

## QUANTIZATION METHODS
**Post Training Quantization**(PTQ)
- Here we will already have a pre trained model which we will calibrate the trained weights and we will get the Quantized model.
- this generally results some lost data for weights and reduces accuracy.

**Quantization Aware Training**(QAT)
- Here say we have some trained model-> quantization -> fine tuning - which means we wil get some new trained model and get the quantized model. 

## Perform Quantization
- **Symmetric Quantization** - 
  - **Batch Normalization** - we compute mean and variance over a mini batch and get some weight x becomes x^ and then we shift the learned parameters accordingly yx + b becomes yx^ + b this is done to centre the weights b/w -1< b <1
  - the weights can similarly be quantized into uint8 (unsigned 8 bits) which means it will be unsigned and remove the -ve no.s, this is done using min max scaling scale factor = xmax - xmin/qmax-qmin, q will be 255, then we will convert weight's value/scale factor and round it.
- **Asymmetric Quantization** 
  - where weights say range [-20,..., 1000] we do the same thing divide by the scale factor but then since its unsigned we will just add the same no.'s absolute value which means the +ve integer value making it zero. eg. scale factor 3.4 and weight is -20 then we will just make it -20/3.4 + 20/3.4 and make it zero. the number added is called **zero point**.

  ### 1-bit LLMs
- LLM has 7b params, for better inferencing we quantize model to 7bits and use finetuning techniques acc.
- the idea of this 1bit LLM is that every single weight is ternary {-1, 0, 1} can have only three values.
- it still matches full precision of FP16 or BF16(Brain Floating point)
- model still matches perplexity and end to end task performance. 
- given weights 1st row is [0.2961, -0.0495, ..., -0.4765]
- general summation(wx +b) has w*x + b here with 1bit(1.58bits) we will only have addition, this is parito improvement
- As opposed to traditional LLMs 1bit LLM's matrix multiplication is only addition since they use the ternary weights {-1, 0, 1}
- equation from paper of Quantization Function ->
  - n = no. of rows, m = no. of columns in weights matrice, we take summation of all weights and divide by n*m this produces a scale factor sorta thing called y
  - next we divide all weights by this scale factor 
  - now we round these to the nearest integer 
  - since rounding might make integers 2 or -2 or 3 or -3 these get clipped back to 1 or -1 only 
  - weights are highly redundant and models get overly parameterized
- memory and latency for inferencing gets decreased 