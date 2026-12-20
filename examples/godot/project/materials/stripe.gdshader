shader_type canvas_item;
render_mode unshaded;
#line 40 "res://materials/stripe.gdshader"
void fragment() {
    float stripe = 1.0 / UV.x;
    COLOR = vec4(stripe, 0.25, 0.75, 1.0);
}
