shader_type spatial;
render_mode cull_back;
uniform float sheen = 0.5;

float hash3(vec3 p) { p = fract(p * 0.3183099 + 0.1); p *= 17.0; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
float n3(vec3 x) {
	vec3 i = floor(x), f = fract(x); f = f * f * (3.0 - 2.0 * f);
	return mix(mix(mix(hash3(i), hash3(i + vec3(1, 0, 0)), f.x), mix(hash3(i + vec3(0, 1, 0)), hash3(i + vec3(1, 1, 0)), f.x), f.y),
		mix(mix(hash3(i + vec3(0, 0, 1)), hash3(i + vec3(1, 0, 1)), f.x), mix(hash3(i + vec3(0, 1, 1)), hash3(i + vec3(1, 1, 1)), f.x), f.y), f.z);
}
varying vec3 lp;
void vertex() { lp = VERTEX; }
void fragment() {
	vec3 c = pow(COLOR.rgb, vec3(2.2));
	float px = length(fwidth(lp)) * 900.0;
	float n = mix(n3(lp * vec3(900.0, 420.0, 900.0)), 0.5, clamp(px - 0.6, 0.0, 1.0));
	ALBEDO = c * (0.55 + 0.95 * n);
	NORMAL = normalize(NORMAL + (n - 0.5) * 0.7 * VIEW.yzx);
	float f = pow(1.0 - clamp(dot(NORMAL, VIEW), 0.0, 1.0), 4.0);
	ALBEDO += vec3(0.10, 0.07, 0.05) * f * sheen;
	ROUGHNESS = UV.y;
	METALLIC = UV.x;
	SPECULAR = 0.28;
}
