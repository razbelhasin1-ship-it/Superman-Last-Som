shader_type spatial;
render_mode cull_back;
// Skin: light bleeds past the terminator, reddest channel furthest. Works without any screen passes.
uniform sampler2D albedo_tex : source_color, filter_linear_mipmap_anisotropic;
uniform sampler2D normal_tex : hint_normal, filter_linear_mipmap;
uniform vec3 scatter = vec3(0.42, 0.17, 0.09);
uniform float normal_depth : hint_range(0.0, 2.0) = 0.8;
uniform float frost : hint_range(0.0, 1.0) = 0.0;

void fragment() {
	vec4 a = texture(albedo_tex, UV);
	ALBEDO = a.rgb;
	NORMAL_MAP = texture(normal_tex, UV).xyz;
	NORMAL_MAP_DEPTH = normal_depth;
	ROUGHNESS = mix(0.68, 0.50, a.a);
	SPECULAR = 0.42 * a.a + 0.12;
	// peach fuzz catching light at grazing angles
	float f = pow(1.0 - clamp(dot(NORMAL, VIEW), 0.0, 1.0), 3.0);
	ALBEDO += vec3(0.10, 0.065, 0.045) * f * a.a;
}

void light() {
	float ndl = dot(NORMAL, LIGHT);
	vec3 d = clamp((ndl + scatter) / (1.0 + scatter), 0.0, 1.0);
	DIFFUSE_LIGHT += d * d * (1.35 - 0.35 * d) * ATTENUATION * LIGHT_COLOR / PI;
	vec3 h = normalize(LIGHT + VIEW);
	float nl = max(ndl, 0.0);
	float ndh = max(dot(NORMAL, h), 0.0);
	float r2 = ROUGHNESS * ROUGHNESS;
	float a2 = r2 * r2;
	float q = ndh * ndh * (a2 - 1.0) + 1.0;
	float fr = 0.028 + 0.972 * pow(1.0 - max(dot(LIGHT, h), 0.0), 5.0);
	float ndv = max(dot(NORMAL, VIEW), 0.05);
	float v = 0.25 / mix(nl * ndv + 0.05, 1.0, r2);
	SPECULAR_LIGHT += LIGHT_COLOR * ATTENUATION * nl * min(a2 / (PI * q * q), 8.0) * fr * v * SPECULAR_AMOUNT;
}
