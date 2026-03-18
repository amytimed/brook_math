use brook_math::MathOutput;

fn main() {
    // get all args
    let args: Vec<String> = std::env::args().collect();
    let expr = if args.len() > 1 {
        args[1..].join(" ")
    } else {
        println!("Usage: brook-math <expression>");
        return;
    };
    match brook_math::evaluate_multiline(&expr) {
        Ok((MathOutput::PureExpr(_, v), _)) => {
            println!("{}", v);
        }
        Ok((MathOutput::Value(v), _)) => {
            println!("{}", v);
        }
        Ok((MathOutput::Ok, _)) => {
            println!("OK");
        }
        Ok((MathOutput::Fail(msg), _)) => {
            println!("🚫 no: `{}` does not hold", msg);
        }
        Err(e) => {
            println!("Error: {}", e);
        }
    }
}