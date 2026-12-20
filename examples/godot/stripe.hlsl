// Standalone backend equivalent of the canvas-item fragment.
#line 40 "res://materials/stripe.gdshader"
float4 main(float2 UV : TEXCOORD0) : SV_Target {
    float stripe = 1.0 / UV.x;
    return float4(stripe, 0.25, 0.75, 1.0);
}
