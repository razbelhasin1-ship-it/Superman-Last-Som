shader_type spatial;
render_mode cull_disabled;
// Fits a smooth sheet through a 7 x 9 net and adds the folds the net is too coarse to carry.
const int COLS = 7;
const int ROWS = 9;
uniform vec3 net[63];
uniform sampler2D outer_tex : source_color, filter_linear_mipmap_anisotropic, repeat_disable;
uniform sampler2D lining_tex : source_color, filter_linear_mipmap, repeat_disable;
uniform float flutter_scale = 1.0;
uniform float cloth_time = 0.0;
uniform float rush = 0.0;            // 0 still air .. 1 streaming
uniform float rough = 0.72;
uniform float sheen = 0.16;
uniform bool alpha_cut = false;
uniform float lining_glow = 0.0;
varying float fold;

vec3 at(int x, int y) { return net[clamp(y, 0, ROWS - 1) * COLS + clamp(x, 0, COLS - 1)]; }
vec3 row(int y, int x, vec4 w) { return at(x - 1, y) * w.x + at(x, y) * w.y + at(x + 1, y) * w.z + at(x + 2, y) * w.w; }
vec4 cr(float t) {
	float a = t * t, b = a * t;
	return 0.5 * vec4(-t + 2.0 * a - b, 2.0 - 5.0 * a + 3.0 * b, t + 4.0 * a - 3.0 * b, b - a);
}
vec4 dcr(float t) {
	float a = t * t;
	return 0.5 * vec4(-1.0 + 4.0 * t - 3.0 * a, -10.0 * t + 9.0 * a, 1.0 + 8.0 * t - 9.0 * a, 3.0 * a - 2.0 * t);
}

void vertex() {
	float fx = VERTEX.x * float(COLS - 1), fy = VERTEX.y * float(ROWS - 1);
	int x = min(int(fx), COLS - 2), y = min(int(fy), ROWS - 2);
	float tx = fx - float(x), ty = fy - float(y);
	vec4 wx = cr(tx), wy = cr(ty), dx = dcr(tx), dy = dcr(ty);
	vec3 r0 = row(y - 1, x, wx), r1 = row(y, x, wx), r2 = row(y + 1, x, wx), r3 = row(y + 2, x, wx);
	vec3 p = r0 * wy.x + r1 * wy.y + r2 * wy.z + r3 * wy.w;
	vec3 dv = (r0 * dy.x + r1 * dy.y + r2 * dy.z + r3 * dy.w) * float(ROWS - 1);
	vec3 du = (row(y - 1, x, dx) * wy.x + row(y, x, dx) * wy.y + row(y + 1, x, dx) * wy.z + row(y + 2, x, dx) * wy.w) * float(COLS - 1);
	vec3 n = normalize(cross(du, dv));
	// folds: where the net gathers, cloth piles into vertical pleats
	float w = length(du);
	float gather = clamp(1.25 - w / 1.1, 0.0, 1.0);
	float v = VERTEX.y;
	float ph = VERTEX.x * 44.0 + sin(v * 3.0 + VERTEX.x * 5.0) * 0.7;
	float amp = (0.006 + 0.026 * gather) * smoothstep(0.0, 0.16, v) * flutter_scale;
	amp *= mix(1.0, 0.45, rush);
	// waves run down the cloth, faster and tighter the harder the air pulls
	float k1 = 11.0 + 8.0 * rush;
	float a1 = v * k1 - cloth_time * (9.0 + 22.0 * rush) + sin(VERTEX.x * 5.0 + cloth_time * 1.7) * 0.9;
	float ra = (0.004 + 0.034 * rush) * v * flutter_scale;
	float rip = sin(a1) * ra;
	float s = sin(ph);
	p += n * ((s + 0.9) * amp + rip);
	vec3 du2 = du + n * cos(ph) * 44.0 * amp;
	dv += n * cos(a1) * ra * k1;
	fold = s * gather;
	VERTEX = p;
	NORMAL = normalize(cross(du2, dv));
	TANGENT = normalize(du2);
	BINORMAL = normalize(dv);
}

void fragment() {
	vec4 c;
	if (!FRONT_FACING) {
		c = texture(outer_tex, UV);
	} else {
		c = texture(lining_tex, UV);
		EMISSION = c.rgb * lining_glow;
	}
	if (alpha_cut && c.a < 0.5) discard;
	ALBEDO = c.rgb * (0.80 + 0.20 * smoothstep(-0.9, 0.5, FRONT_FACING ? -fold : fold));
	float f = pow(1.0 - clamp(abs(dot(NORMAL, VIEW)), 0.0, 1.0), 3.0);
	ALBEDO += (c.rgb * 0.8 + 0.04) * f * sheen;
	ROUGHNESS = rough;
	SPECULAR = 0.25;
	// thin cloth glows a little against the sun
	BACKLIGHT = c.rgb * 0.28;
}
