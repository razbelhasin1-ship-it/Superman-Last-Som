shader_type spatial;
render_mode cull_back, shadows_disabled;
// Shell-grown curls. UV = place on the scalp in metres, UV2 = (shell height, density).
uniform sampler2D curl_tex : filter_linear_mipmap, repeat_enable;
uniform float tile = 6.6;
uniform vec3 tip : source_color = vec3(0.24, 0.155, 0.10);

void fragment() {
	float s = UV2.x;
	vec2 uv = UV * tile;
	// every clump leans and winds as it grows
	uv += vec2(sin(s * 5.0), cos(s * 5.0)) * 0.012 * s;
	vec3 t = texture(curl_tex, uv).xyz;
	float px = length(fwidth(uv));
	float h = mix(t.z, 0.72, smoothstep(0.02, 0.09, px));          // far away: a soft solid cap
	float keep = h * (0.35 + 0.75 * UV2.y);
	if (keep < s * 0.90 - 0.06) discard;
	vec3 root = pow(COLOR.rgb, vec3(2.2));
	ALBEDO = mix(root * 0.45, mix(root * 1.6, tip, 0.45), s * s * (0.35 + 0.65 * h));
	vec2 g = (t.xy - 0.5) * 1.5 * (1.0 - smoothstep(0.02, 0.09, px));
	NORMAL = normalize(NORMAL + (VIEW_MATRIX * vec4(g.x, 0.0, g.y, 0.0)).xyz);
	ROUGHNESS = 0.58;
	SPECULAR = 0.30;
	AO = 0.35 + 0.65 * s;
}
