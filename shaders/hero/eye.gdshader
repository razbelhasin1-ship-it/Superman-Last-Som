shader_type spatial;
render_mode cull_back;
// UV is the straight-on view of the eye, centred on the pupil; |uv| is the angle from its axis.
uniform vec3 inner_col : source_color = vec3(0.52, 0.31, 0.11);
uniform vec3 outer_col : source_color = vec3(0.30, 0.29, 0.13);
uniform float pupil : hint_range(0.05, 0.3) = 0.135;
uniform float heat : hint_range(0.0, 1.0) = 0.0;
uniform vec3 heat_col : source_color = vec3(1.0, 0.16, 0.05);

float h1(float n) { return fract(sin(n * 127.1) * 43758.5453); }
float vn(float x) { float i = floor(x), f = fract(x); f = f * f * (3.0 - 2.0 * f); return mix(h1(i), h1(i + 1.0), f); }

void fragment() {
	vec2 p = (UV - 0.5) * 2.4;
	float t0 = length(p);
	// the iris sits behind the cornea: slide it with the view
	vec3 v = normalize((vec4(VIEW, 0.0) * VIEW_MATRIX * MODEL_MATRIX).xyz);
	p += vec2(v.x, -v.y) * 0.05 * smoothstep(0.55, 0.2, t0);
	float t = length(p);
	float a = atan(p.y, p.x);
	float iris = smoothstep(0.435, 0.405, t);
	float k = clamp((t - pupil) / (0.42 - pupil), 0.0, 1.0);
	float fib = vn(a * 26.0 + 40.0) * 0.55 + vn(a * 61.0 + 90.0 + k * 3.0) * 0.45;
	vec3 ic = mix(inner_col, outer_col, smoothstep(0.12, 0.75, k + (fib - 0.5) * 0.35));
	ic *= 0.55 + 0.9 * fib * (1.0 - 0.5 * k);
	ic *= 1.0 - 0.80 * smoothstep(0.72, 1.0, k);
	ic *= smoothstep(-0.02, 0.10, t - pupil);
	vec3 sc = mix(vec3(0.72, 0.68, 0.63), vec3(0.62, 0.42, 0.36), smoothstep(0.6, 1.15, t0));
	vec3 c = mix(sc, ic, iris);
	// the upper lid shades the eye
	c *= mix(1.0, 0.50, smoothstep(0.05, 0.60, -(UV.y - 0.5) * 2.4));
	ALBEDO = c;
	ROUGHNESS = 0.06;
	SPECULAR = 0.55;
	float core = smoothstep(0.62, 0.0, t);
	EMISSION = heat * (heat_col * (0.8 + 5.0 * core) + vec3(1.0, 0.75, 0.45) * 7.0 * smoothstep(0.24, 0.0, t));
}
